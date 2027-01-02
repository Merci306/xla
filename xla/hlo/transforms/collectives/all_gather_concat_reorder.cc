/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/hlo/transforms/collectives/all_gather_concat_reorder.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

bool SameReplicaGroups(const HloAllGatherInstruction* a,
                       const HloAllGatherInstruction* b) {
  const auto& groups_a = a->replica_groups();
  const auto& groups_b = b->replica_groups();
  if (groups_a.size() != groups_b.size()) {
    return false;
  }
  for (size_t i = 0; i < groups_a.size(); ++i) {
    const auto& ids_a = groups_a[i].replica_ids();
    const auto& ids_b = groups_b[i].replica_ids();
    if (ids_a.size() != ids_b.size()) {
      return false;
    }
    for (int j = 0; j < ids_a.size(); ++j) {
      if (ids_a[j] != ids_b[j]) {
        return false;
      }
    }
  }
  return true;
}

bool SameFrontendAttributes(const FrontendAttributes& a,
                            const FrontendAttributes& b) {
  if (a.map_size() != b.map_size()) {
    return false;
  }
  for (const auto& [key, value] : a.map()) {
    auto it = b.map().find(key);
    if (it == b.map().end() || it->second != value) {
      return false;
    }
  }
  return true;
}

bool CanReorderConcatOfAllGathers(const HloInstruction* inst) {
  if (inst->opcode() != HloOpcode::kConcatenate || inst->operand_count() < 2 ||
      !inst->shape().IsArray() || inst->shape().is_dynamic() ||
      inst->HasControlDependencies()) {
    return false;
  }

  const int64_t concat_dim = inst->concatenate_dimension();
  const HloAllGatherInstruction* first_ag = nullptr;
  int64_t ag_dim = -1;
  int64_t shard_ag_dim_size = -1;
  absl::flat_hash_set<const HloInstruction*> seen_ags;

  for (const HloInstruction* operand : inst->operands()) {
    if (operand->opcode() != HloOpcode::kAllGather ||
        operand->operand_count() != 1 || !operand->shape().IsArray() ||
        operand->shape().is_dynamic() ||
        operand->operand(0)->shape().is_dynamic() ||
        operand->user_count() != 1 || operand->IsRoot() ||
        operand->HasControlDependencies()) {
      return false;
    }
    // Distinctness avoids duplicating network traffic when the same all-gather
    // appears more than once in the concatenate.
    if (!seen_ags.insert(operand).second) {
      return false;
    }

    const auto* ag = Cast<HloAllGatherInstruction>(operand);
    if (ag->constrain_layout()) {
      return false;
    }
    if (ag->all_gather_dimension() == concat_dim) {
      return false;
    }

    if (first_ag == nullptr) {
      first_ag = ag;
      ag_dim = ag->all_gather_dimension();
      shard_ag_dim_size = ag->operand(0)->shape().dimensions(ag_dim);
      continue;
    }

    if (ag->all_gather_dimension() != ag_dim ||
        ag->operand(0)->shape().dimensions(ag_dim) != shard_ag_dim_size ||
        ag->channel_id().has_value() != first_ag->channel_id().has_value() ||
        ag->use_global_device_ids() != first_ag->use_global_device_ids() ||
        ag->raw_backend_config_string() !=
            first_ag->raw_backend_config_string() ||
        !SameFrontendAttributes(ag->frontend_attributes(),
                                first_ag->frontend_attributes()) ||
        ag->has_sharding() != first_ag->has_sharding() ||
        (ag->has_sharding() && ag->sharding() != first_ag->sharding()) ||
        !SameReplicaGroups(ag, first_ag)) {
      return false;
    }
  }

  return first_ag != nullptr;
}

}  // namespace

absl::StatusOr<bool> AllGatherConcatReorder::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  int64_t next_channel_id = hlo_query::NextChannelId(*module);
  bool changed = false;

  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* inst : computation->MakeInstructionPostOrder()) {
      if (!CanReorderConcatOfAllGathers(inst)) {
        continue;
      }

      const int64_t concat_dim = inst->concatenate_dimension();
      auto* first_ag = Cast<HloAllGatherInstruction>(inst->mutable_operand(0));
      const int64_t ag_dim = first_ag->all_gather_dimension();
      const int64_t shard_ag_dim_size =
          first_ag->operand(0)->shape().dimensions(ag_dim);

      std::vector<HloInstruction*> old_ags;
      std::vector<HloInstruction*> local_operands;
      old_ags.reserve(inst->operand_count());
      local_operands.reserve(inst->operand_count());
      for (HloInstruction* operand : inst->mutable_operands()) {
        old_ags.push_back(operand);
        local_operands.push_back(operand->mutable_operand(0));
      }

      Shape local_concat_shape = inst->shape();
      local_concat_shape.set_dimensions(ag_dim, shard_ag_dim_size);
      HloInstruction* local_concat =
          computation->AddInstruction(HloInstruction::CreateConcatenate(
              local_concat_shape, local_operands, concat_dim));
      local_concat->set_metadata(inst->metadata());

      std::optional<int64_t> channel_id =
          first_ag->channel_id().has_value()
              ? std::optional<int64_t>(next_channel_id++)
              : std::nullopt;
      HloInstruction* new_ag =
          computation->AddInstruction(HloInstruction::CreateAllGather(
              inst->shape(), {local_concat}, ag_dim, first_ag->device_list(),
              /*constrain_layout=*/false, channel_id,
              first_ag->use_global_device_ids()));
      new_ag->set_metadata(first_ag->metadata());
      new_ag->set_frontend_attributes(first_ag->frontend_attributes());
      if (!first_ag->raw_backend_config_string().empty()) {
        new_ag->set_raw_backend_config_string(
            first_ag->raw_backend_config_string());
      }
      if (first_ag->has_sharding()) {
        new_ag->set_sharding(first_ag->sharding());
      }

      VLOG(2) << "Reordered " << inst->name() << " before " << old_ags.size()
              << " all-gathers -> " << new_ag->ToString();

      ABSL_RETURN_IF_ERROR(inst->ReplaceAllUsesWith(new_ag));
      ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(inst));
      for (HloInstruction* old_ag : old_ags) {
        ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(old_ag));
      }
      changed = true;
    }
  }

  return changed;
}

}  // namespace xla
