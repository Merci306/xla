/* Copyright 2016 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/hlo_memory_scheduler.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/die_if_null.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/numbers.h"
#include "tsl/profiler/lib/scoped_annotation.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/transforms/simplifiers/memory_scheduler.pb.h"
#include "xla/hlo/transforms/simplifiers/memory_scheduler_metrics.pb.h"
#include "xla/service/buffer_value.h"
#include "xla/service/heap_simulator/heap_simulator.h"
#include "xla/service/hlo_value.h"
#include "xla/service/logical_buffer.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"

namespace xla {
namespace {

using ::tsl::strings::HumanReadableNumBytes;

// Class implementing a list scheduler of HLO instructions which produces a
// sequence which minimizes memory usage by preferring to schedule the node that
// frees bigger buffer and defines smaller outputs.
//
// Note that list scheduler is a greedy algorithm which cannot guarantee a
// global optimal solution. As a counterexample, considering the following
// graph:
//
//      +--> B ===> C -------+
// A -> |                    |
//      |                    v
//      +--> D ---> F=======>G
//      |           ^
//      |           |
//      +--> E -----+
//
//  --> : Buffer with size 1
//  ==> : Buffer with size 2
//
// The list scheduler will always try to defer scheduling B in a greedy way
// since its output buffer is bigger than input. The sequence it creates will
// be:
//   A D E F B C G
// , which has a maximum memory usage of 6 (B is alive while F is executing).
//
// An optimal way to schedule the previous graph is:
//   A B C D E F G
// , which has a maximum memory usage of 5 (when F is executing).
//
class ListScheduler {
 public:
  // Construct and return a memory-minimizing sequence of HLO instructions
  // containing the given HLO computation.
  static absl::StatusOr<HloInstructionSequence> Run(
      HloComputation* computation, const HloAliasAnalysis& alias_analysis,
      const BufferValue::SizeFunction* absl_nonnull size_function) {
    ListScheduler scheduler(computation, alias_analysis, size_function);
    return scheduler.CreateSchedule();
  }

  // Returns whether the memory used by the given HLO should be ignored by the
  // scheduling heuristic.
  static bool IgnoreInstruction(const HloInstruction& instruction) {
    return instruction.opcode() == HloOpcode::kParameter ||
           instruction.opcode() == HloOpcode::kConstant;
  }

  // The UseRanges in buffer_uses_ refer to this object's value_index_pool_.
  ListScheduler(const ListScheduler&) = delete;
  ListScheduler& operator=(const ListScheduler&) = delete;

 private:
  // The scheduling priority of an instruction is first the number of bytes
  // freed by scheduling the instruction, and second (tie-breaker) by the number
  // of users. This is represented as a std::pair containing these two values
  // (first element is the bytes freed). std::pair provides the necessary
  // comparison operators.
  using Priority = std::pair<int64_t, int64_t>;

  // Index of an HloValue in the per computation tables values_ and
  // unscheduled_use_count_.
  using ValueIndex = int32_t;

  // A count of unscheduled uses never exceeds the instruction count plus one
  // (the live out use).
  using UseCount = int32_t;

  // The buffers an instruction uses, as a range of value_index_pool_. The
  // first accounted of them are the buffers whose memory the scheduling
  // heuristic accounts for; the rest belong to parameters and constants.
  struct UseRange {
    int64_t begin = 0;
    int64_t size = 0;
    int64_t accounted = 0;
  };

  ListScheduler(HloComputation* computation,
                const HloAliasAnalysis& alias_analysis,
                const BufferValue::SizeFunction* absl_nonnull size_function)
      : computation_(computation),
        size_function_(ABSL_DIE_IF_NULL(size_function)) {
    const HloDataflowAnalysis& dataflow_analysis =
        alias_analysis.dataflow_analysis();
    CHECK_LT(computation->instruction_count(),
             std::numeric_limits<UseCount>::max());

    // Assigns a dense index to each HloValue the first time it is seen.
    absl::flat_hash_map<const HloValue*, ValueIndex> value_indices;
    value_indices.reserve(computation->instruction_count());
    std::vector<bool> ignored;
    auto index_of = [&](const HloValue* value) -> ValueIndex {
      auto [it, inserted] = value_indices.try_emplace(
          value, static_cast<ValueIndex>(values_.size()));
      if (inserted) {
        CHECK_LE(values_.size(),
                 static_cast<size_t>(std::numeric_limits<ValueIndex>::max()));
        values_.push_back(value);
        ignored.push_back(IgnoreBuffer(*value));
        unscheduled_use_count_.push_back(0);
      }
      return it->second;
    };

    // Completes the range appended to the pool from begin on: the accounted
    // buffers are moved in front of the ignored ones.
    auto finish_range = [&](int64_t begin) -> UseRange {
      auto range_begin = value_index_pool_.begin() + begin;
      auto ignored_begin =
          std::partition(range_begin, value_index_pool_.end(),
                         [&](ValueIndex index) { return !ignored[index]; });
      const int64_t size = value_index_pool_.end() - range_begin;
      const int64_t accounted = ignored_begin - range_begin;
      return UseRange{begin, size, accounted};
    };

    // The flattened value set of an instruction as value indices, appended to
    // the pool once per instruction and shared by all of its users.
    absl::flat_hash_map<const HloInstruction*, UseRange> flattened_ranges;
    flattened_ranges.reserve(computation->instruction_count());
    auto flattened_range = [&](const HloInstruction* inst) -> UseRange {
      auto [it, inserted] = flattened_ranges.try_emplace(inst);
      if (inserted) {
        const HloValueSet value_set =
            dataflow_analysis.GetFlattenedValueSet(inst);
        const int64_t begin = value_index_pool_.size();
        for (const HloValue* value : value_set.values()) {
          value_index_pool_.push_back(index_of(value));
        }
        it->second = finish_range(begin);
      }
      return it->second;
    };

    // Create a map containing the HloValue uses for each HLO instruction: the
    // union of the flattened value sets of its operands.
    buffer_uses_.reserve(computation->instruction_count());
    std::vector<ValueIndex> union_indices;
    for (auto* instruction : computation->instructions()) {
      const HloInstruction::InstructionVector& operands =
          instruction->operands();
      if (operands.empty()) {
        buffer_uses_[instruction] = UseRange();
        continue;
      }
      // Instructions whose operands are all the same instruction share its
      // flattened value list.
      if (std::all_of(operands.begin(), operands.end(),
                      [&](const HloInstruction* operand) {
                        return operand == operands.front();
                      })) {
        buffer_uses_[instruction] = flattened_range(operands.front());
        continue;
      }
      // The union is appended to the pool only after every operand's own
      // range is, so that finish_range partitions the union alone.
      union_indices.clear();
      for (const HloInstruction* operand : operands) {
        absl::Span<const ValueIndex> operand_indices =
            AllUses(flattened_range(operand));
        union_indices.insert(union_indices.end(), operand_indices.begin(),
                             operand_indices.end());
      }
      std::sort(union_indices.begin(), union_indices.end());
      union_indices.erase(
          std::unique(union_indices.begin(), union_indices.end()),
          union_indices.end());
      const int64_t begin = value_index_pool_.size();
      value_index_pool_.insert(value_index_pool_.end(), union_indices.begin(),
                               union_indices.end());
      buffer_uses_[instruction] = finish_range(begin);
    }

    // Precompute bytes defined for each instruction.
    bytes_defined_.reserve(computation->instruction_count());
    for (auto* instruction : computation->instructions()) {
      int64_t bytes_defined = 0;
      if (!IgnoreInstruction(*instruction)) {
        dataflow_analysis.GetInstructionValueSet(instruction)
            .ForEachElement([&](const ShapeIndex& index,
                                const HloValueSet& value_set) {
              if (dataflow_analysis.ValueIsDefinedAt(instruction, index)) {
                bytes_defined += (*size_function_)(
                    dataflow_analysis.GetValueDefinedAt(instruction, index));
              }
            });
      }
      bytes_defined_[instruction] = bytes_defined;
    }

    // Initialize unscheduled use counts.
    for (auto* instruction : computation->instructions()) {
      for (ValueIndex index : AllUses(buffer_uses_.at(instruction))) {
        ++unscheduled_use_count_[index];
      }
    }

    // Buffers live out of the computation have an implicit use at the end of
    // the computation.
    const UseRange live_out = flattened_range(computation->root_instruction());
    for (ValueIndex index : AllUses(live_out)) {
      ++unscheduled_use_count_[index];
    }
  }

  // All value indices of range.
  absl::Span<const ValueIndex> AllUses(const UseRange& range) const {
    return absl::MakeConstSpan(value_index_pool_)
        .subspan(range.begin, range.size);
  }

  // The prefix of range whose memory the scheduling heuristic accounts for.
  absl::Span<const ValueIndex> AccountedUses(const UseRange& range) const {
    return absl::MakeConstSpan(value_index_pool_)
        .subspan(range.begin, range.accounted);
  }

  // Returns whether the memory used by the given buffer should be ignored by
  // the scheduling heuristic.
  static bool IgnoreBuffer(const HloValue& buffer) {
    return IgnoreInstruction(*buffer.instruction());
  }

  // An entry in the worklist used by CreateSchedule.  Corresponds to one
  // HloInstruction, plus some cached metadata, saved for the purposes of making
  // BytesFreedIfScheduled fast.
  struct ReadyListEntry {
    HloInstruction* instruction;

    // The total size of all buffers defined by this instruction.
    int64_t bytes_defined;

    // The buffers used by this instruction whose memory the heuristic
    // accounts for, as indices into unscheduled_use_count_, which is read at
    // the time of the query.
    absl::Span<const ValueIndex> accounted_uses;
  };

  // Creates a ReadyListEntry for the given instruction.
  ReadyListEntry MakeReadyListEntry(HloInstruction* instruction) {
    return ReadyListEntry{instruction, bytes_defined_.at(instruction),
                          AccountedUses(buffer_uses_.at(instruction))};
  }

  // Returns the number of bytes freed *after* the HLO instruction finishes.
  // The current List algorithm only considers two states for an instruction:
  // right before it runs, and after it finishes. We don't represent memory
  // usage during the execution of an instruction. But if the instruction calls
  // subcomputations, they are only live during the instruction's execution.
  // We end up counting the memory used by subcomputations as memory "defined"
  // by the instruction. This is not entirely accurate, but it is more accurate
  // than not taking subcomputations into account at all. In the future, we may
  // improve accounting for subcomputation memory (b/65409243).
  int64_t BytesFreedIfScheduled(const ReadyListEntry& entry) {
    auto instruction = entry.instruction;
    auto opcode = instruction->opcode();

    // Scheduling the outfeed early and the infeed late gives more time to the
    // communicating processor to do its work.
    if (opcode == HloOpcode::kOutfeed &&
        !instruction->outfeed_config().empty()) {
      return std::numeric_limits<int64_t>::max();
    }
    if (opcode == HloOpcode::kInfeed && !instruction->infeed_config().empty()) {
      return std::numeric_limits<int64_t>::min();
    }

    int64_t freed_bytes = 0;
    for (ValueIndex index : entry.accounted_uses) {
      if (unscheduled_use_count_[index] == 1) {
        freed_bytes += (*size_function_)(*values_[index]);
      }
    }
    return freed_bytes - entry.bytes_defined;
  }

  // Constructs the scheduling priority of the given instruction.
  Priority GetPriority(const ReadyListEntry& entry) {
    // Try to cluster scalars as close together as possible so that if they are
    // in unfused hlos, they can still live in machine registers without
    // excessive spilling.
    if (ShapeUtil::IsEffectiveScalar(entry.instruction->shape())) {
      return {std::numeric_limits<int64_t>::max(),
              std::numeric_limits<int64_t>::max()};
    }
    return {BytesFreedIfScheduled(entry), entry.instruction->user_count()};
  }

  HloInstructionSequence CreateSchedule() {
    HloInstructionSequence schedule;

    // Populate the ready list with instructions which have no operands or
    // control predecessors.
    absl::flat_hash_map<const HloInstruction*, int64_t> unscheduled_pred_count;
    for (auto* instruction : computation_->instructions()) {
      // TODO(b/34466113): Replace this and above with successors() or
      // predecessors() when these methods are added to HloInstruction.
      for (HloInstruction* user : instruction->users()) {
        unscheduled_pred_count[user]++;
      }
      for (HloInstruction* succ : instruction->control_successors()) {
        unscheduled_pred_count[succ]++;
      }
    }

    // Use a multimap to sort ReadyListEntry according to their priority.
    std::multimap<Priority, ReadyListEntry> ready_queue;

    // Map of ready instructions to their iterators in ready_queue.
    absl::flat_hash_map<const HloInstruction*,
                        std::multimap<Priority, ReadyListEntry>::iterator>
        ready_instructions;

    auto add_to_ready_queue = [&](HloInstruction* inst) {
      auto entry = MakeReadyListEntry(inst);
      auto it = ready_queue.emplace(GetPriority(entry), std::move(entry));
      ready_instructions[inst] = it;
    };

    for (auto* instruction : computation_->instructions()) {
      if (instruction->operands().empty() &&
          instruction->control_predecessors().empty()) {
        add_to_ready_queue(instruction);
      }
    }

    while (!ready_queue.empty()) {
      // Remove the selected instruction from the ready list and add it to the
      // schedule.
      auto best_it = ready_queue.end();
      --best_it;
      HloInstruction* best = best_it->second.instruction;
      VLOG(2) << "Schedule instruction: " << best->ToShortString()
              << " Bytes freed: " << best_it->first.first;
      ready_queue.erase(best_it);
      ready_instructions.erase(best);
      schedule.push_back(best);
      scheduled_instructions_.insert(best);

      bool adjust_ready_queue = false;
      // Update the unscheduled uses of the logical buffers.
      for (ValueIndex index : AllUses(buffer_uses_.at(best))) {
        UseCount& count = unscheduled_use_count_[index];
        CHECK_GT(count, 0);
        --count;
        if (count == 1) {
          adjust_ready_queue = true;
        }
      }

      // Add new instructions to ready list.
      auto update_pred_count = [&](HloInstruction* inst) {
        int64_t pred_count = --unscheduled_pred_count.at(inst);
        CHECK_GE(pred_count, 0);
        if (pred_count == 0) {
          add_to_ready_queue(inst);
        }
      };
      // TODO(b/34466113): Replace this and above with successors() or
      // predecessors() when these methods are added to HloInstruction.
      for (HloInstruction* user : best->users()) {
        update_pred_count(user);
      }
      for (HloInstruction* succ : best->control_successors()) {
        update_pred_count(succ);
      }
      // The unscheduled use count for a buffer has changed to 1, so the
      // priorities of some ready instructions may go up. We update them in the
      // ready queue, so that they can appear earlier.
      if (adjust_ready_queue) {
        for (HloInstruction* operand : best->operands()) {
          for (HloInstruction* operand_user : operand->users()) {
            auto ready_instructions_it = ready_instructions.find(operand_user);
            if (ready_instructions_it == ready_instructions.end()) {
              continue;
            }
            auto ready_queue_it = ready_instructions_it->second;
            auto& entry = ready_queue_it->second;
            Priority new_priority = GetPriority(entry);
            if (new_priority == ready_queue_it->first) {
              continue;
            }
            // Create a new entry in ready_queue, then update
            // ready_instructions[operand_user] to refer to the new entry.
            ready_instructions_it->second =
                ready_queue.emplace(new_priority, std::move(entry));
            // Remove the old entry in ready_queue.
            ready_queue.erase(ready_queue_it);
          }
        }
      }
    }
    CHECK_EQ(schedule.size(), computation_->instruction_count());
    CHECK_EQ(scheduled_instructions_.size(), computation_->instruction_count());

    return schedule;
  }

  HloComputation* computation_;
  const BufferValue::SizeFunction* absl_nonnull size_function_;

  // Per value tables, indexed by ValueIndex: the HloValue and the count of
  // unscheduled HLOs using it.
  std::vector<const HloValue*> values_;
  std::vector<UseCount> unscheduled_use_count_;

  // The value index lists that the UseRanges refer to.
  std::vector<ValueIndex> value_index_pool_;

  // A map containing the HloValues that each instruction uses. Instructions
  // with a single unique operand share the operand's flattened value list.
  absl::flat_hash_map<const HloInstruction*, UseRange> buffer_uses_;

  // A map containing the total bytes defined by each instruction.
  absl::flat_hash_map<const HloInstruction*, int64_t> bytes_defined_;

  // Set of instructions which have been scheduled.
  absl::flat_hash_set<const HloInstruction*> scheduled_instructions_;
};

// Reverse list scheduler that builds a memory-minimizing schedule from the
// computation root backwards, then runs a forward pull-early pass that emits
// ready instructions whenever they strictly free memory.
//
// Forward list scheduling greedily defers instructions whose outputs are larger
// than the buffers they immediately free. In patterns such as backward passes
// with multi-step weight gradients (where an intermediate activation is first
// materialized before a small gradient matmul frees both the intermediate and
// the upstream gradient), forward list scheduling defers the intermediate to
// the end and holds upstream gradients across all layers. Scheduling from the
// root backwards places the small gradient first and pulls its intermediate
// right before it.
class ReverseListScheduler {
 public:
  static absl::StatusOr<HloInstructionSequence> Run(
      HloComputation* computation, const HloAliasAnalysis& alias_analysis,
      const BufferValue::SizeFunction* absl_nonnull size_function) {
    ReverseListScheduler scheduler(computation, alias_analysis, size_function);
    return scheduler.CreateSchedule();
  }

  ReverseListScheduler(const ReverseListScheduler&) = delete;
  ReverseListScheduler& operator=(const ReverseListScheduler&) = delete;

 private:
  using ValueIndex = int32_t;
  using UseCount = int32_t;
  using ReversePriority = std::tuple<int64_t, int64_t, int32_t>;
  using PullPriority = std::pair<int64_t, int32_t>;

  struct UseRange {
    int64_t begin = 0;
    int64_t size = 0;
    int64_t accounted = 0;
  };

  ReverseListScheduler(
      HloComputation* computation, const HloAliasAnalysis& alias_analysis,
      const BufferValue::SizeFunction* absl_nonnull size_function)
      : computation_(computation),
        size_function_(ABSL_DIE_IF_NULL(size_function)) {
    const HloDataflowAnalysis& dataflow_analysis =
        alias_analysis.dataflow_analysis();
    topo_ = computation_->MakeInstructionPostOrder();
    const int32_t num_insts = static_cast<int32_t>(topo_.size());
    CHECK_LT(num_insts, std::numeric_limits<UseCount>::max());

    inst_id_.reserve(num_insts);
    for (int32_t id = 0; id < num_insts; ++id) {
      inst_id_[topo_[id]] = id;
    }

    absl::flat_hash_map<const HloValue*, ValueIndex> value_indices;
    value_indices.reserve(num_insts);
    std::vector<uint8_t> ignored;
    auto index_of = [&](const HloValue* value) -> ValueIndex {
      auto [it, inserted] = value_indices.try_emplace(
          value, static_cast<ValueIndex>(values_.size()));
      if (inserted) {
        CHECK_LE(values_.size(),
                 static_cast<size_t>(std::numeric_limits<ValueIndex>::max()));
        values_.push_back(value);
        const bool is_ignored =
            ListScheduler::IgnoreInstruction(*value->instruction());
        ignored.push_back(is_ignored ? 1 : 0);
        value_sizes_.push_back(is_ignored ? 0 : (*size_function_)(*value));
      }
      return it->second;
    };

    auto finish_range = [&](int64_t begin) -> UseRange {
      auto range_begin = value_index_pool_.begin() + begin;
      auto ignored_begin =
          std::partition(range_begin, value_index_pool_.end(),
                         [&](ValueIndex index) { return !ignored[index]; });
      const int64_t size = value_index_pool_.end() - range_begin;
      const int64_t accounted = ignored_begin - range_begin;
      return UseRange{begin, size, accounted};
    };

    absl::flat_hash_map<const HloInstruction*, UseRange> flattened_ranges;
    flattened_ranges.reserve(num_insts);
    auto flattened_range = [&](const HloInstruction* inst) -> UseRange {
      auto [it, inserted] = flattened_ranges.try_emplace(inst);
      if (inserted) {
        const HloValueSet value_set =
            dataflow_analysis.GetFlattenedValueSet(inst);
        const int64_t begin = value_index_pool_.size();
        for (const HloValue* value : value_set.values()) {
          value_index_pool_.push_back(index_of(value));
        }
        it->second = finish_range(begin);
      }
      return it->second;
    };

    buffer_uses_.resize(num_insts);
    std::vector<ValueIndex> union_indices;
    for (int32_t id = 0; id < num_insts; ++id) {
      const HloInstruction* instruction = topo_[id];
      const HloInstruction::InstructionVector& operands =
          instruction->operands();
      if (operands.empty()) {
        buffer_uses_[id] = UseRange();
        continue;
      }
      if (std::all_of(operands.begin(), operands.end(),
                      [&](const HloInstruction* operand) {
                        return operand == operands.front();
                      })) {
        buffer_uses_[id] = flattened_range(operands.front());
        continue;
      }
      union_indices.clear();
      for (const HloInstruction* operand : operands) {
        absl::Span<const ValueIndex> operand_indices =
            AllUses(flattened_range(operand));
        union_indices.insert(union_indices.end(), operand_indices.begin(),
                             operand_indices.end());
      }
      std::sort(union_indices.begin(), union_indices.end());
      union_indices.erase(
          std::unique(union_indices.begin(), union_indices.end()),
          union_indices.end());
      const int64_t begin = value_index_pool_.size();
      value_index_pool_.insert(value_index_pool_.end(), union_indices.begin(),
                               union_indices.end());
      buffer_uses_[id] = finish_range(begin);
    }

    // Record live-out values before collecting defined values so live-out
    // indices are initialized in values_.
    live_out_ = flattened_range(computation_->root_instruction());

    // Precompute total bytes defined and the indices of defined values for each
    // instruction.
    bytes_defined_.assign(num_insts, 0);
    defined_ranges_.resize(num_insts);
    for (int32_t id = 0; id < num_insts; ++id) {
      const HloInstruction* instruction = topo_[id];
      if (ListScheduler::IgnoreInstruction(*instruction)) {
        continue;
      }
      const int64_t begin = defined_value_pool_.size();
      int64_t bytes_defined = 0;
      dataflow_analysis.GetInstructionValueSet(instruction)
          .ForEachElement([&](const ShapeIndex& index,
                              const HloValueSet& value_set) {
            if (dataflow_analysis.ValueIsDefinedAt(instruction, index)) {
              const HloValue& val =
                  dataflow_analysis.GetValueDefinedAt(instruction, index);
              ValueIndex val_idx = index_of(&val);
              defined_value_pool_.push_back(val_idx);
              bytes_defined += value_sizes_[val_idx];
            }
          });
      defined_ranges_[id] = {
          begin, static_cast<int64_t>(defined_value_pool_.size()) - begin};
      bytes_defined_[id] = bytes_defined;
    }

    // Build reverse index: for each accounted value, which instructions read
    // it.
    value_readers_.resize(values_.size());
    for (int32_t id = 0; id < num_insts; ++id) {
      for (ValueIndex val : AccountedUses(buffer_uses_[id])) {
        value_readers_[val].push_back(id);
      }
    }
  }

  absl::Span<const ValueIndex> AllUses(const UseRange& range) const {
    return absl::MakeConstSpan(value_index_pool_)
        .subspan(range.begin, range.size);
  }

  absl::Span<const ValueIndex> AccountedUses(const UseRange& range) const {
    return absl::MakeConstSpan(value_index_pool_)
        .subspan(range.begin, range.accounted);
  }

  absl::Span<const ValueIndex> DefinedValues(int32_t id) const {
    return absl::MakeConstSpan(defined_value_pool_)
        .subspan(defined_ranges_[id].first, defined_ranges_[id].second);
  }

  HloInstructionSequence CreateSchedule() {
    const int32_t num_insts = static_cast<int32_t>(topo_.size());
    if (num_insts == 0) {
      return HloInstructionSequence();
    }

    // Longest-path forward depth breaks ties in reverse order toward deeper
    // instructions (closer to the end of forward execution), keeping multi-op
    // backward chains grouped with their corresponding layer.
    std::vector<int64_t> forward_depth(num_insts, 0);
    for (int32_t id = 0; id < num_insts; ++id) {
      const HloInstruction* inst = topo_[id];
      int64_t depth = 0;
      for (const HloInstruction* op : inst->operands()) {
        depth = std::max(depth, forward_depth[inst_id_.at(op)] + 1);
      }
      for (const HloInstruction* pred : inst->control_predecessors()) {
        depth = std::max(depth, forward_depth[inst_id_.at(pred)] + 1);
      }
      forward_depth[id] = depth;
    }

    // Phase 1: Build reverse topological order minimizing live memory.
    std::vector<uint8_t> live_after(values_.size(), 0);
    for (ValueIndex val : AccountedUses(live_out_)) {
      live_after[val] = 1;
    }

    std::vector<int32_t> unscheduled_succ_count(num_insts, 0);
    for (int32_t id = 0; id < num_insts; ++id) {
      const HloInstruction* inst = topo_[id];
      for (const HloInstruction* op : inst->unique_operands()) {
        ++unscheduled_succ_count[inst_id_.at(op)];
      }
      for (const HloInstruction* pred : inst->control_predecessors()) {
        ++unscheduled_succ_count[inst_id_.at(pred)];
      }
    }

    std::vector<int64_t> bytes_killed_backward(num_insts, 0);
    auto get_reverse_priority = [&](int32_t id) -> ReversePriority {
      const HloInstruction* inst = topo_[id];
      const HloOpcode opcode = inst->opcode();
      if (opcode == HloOpcode::kInfeed && !inst->infeed_config().empty()) {
        return {std::numeric_limits<int64_t>::max(), forward_depth[id], -id};
      }
      if (opcode == HloOpcode::kOutfeed && !inst->outfeed_config().empty()) {
        return {std::numeric_limits<int64_t>::min(), forward_depth[id], -id};
      }
      if (ListScheduler::IgnoreInstruction(*inst)) {
        return {std::numeric_limits<int64_t>::min() + 1, forward_depth[id],
                -id};
      }
      int64_t newly_live_bytes = 0;
      for (ValueIndex val : AccountedUses(buffer_uses_[id])) {
        if (!live_after[val]) {
          newly_live_bytes += value_sizes_[val];
        }
      }
      return {bytes_killed_backward[id] - newly_live_bytes, forward_depth[id],
              -id};
    };

    std::multimap<ReversePriority, int32_t> ready_queue;
    std::vector<std::optional<std::multimap<ReversePriority, int32_t>::iterator>>
        ready_iters(num_insts);

    auto add_to_reverse_ready = [&](int32_t id) {
      int64_t killed = 0;
      for (ValueIndex val : DefinedValues(id)) {
        if (live_after[val]) {
          killed += value_sizes_[val];
        }
      }
      bytes_killed_backward[id] = killed;
      ready_iters[id] = ready_queue.emplace(get_reverse_priority(id), id);
    };

    for (int32_t id = 0; id < num_insts; ++id) {
      if (unscheduled_succ_count[id] == 0) {
        add_to_reverse_ready(id);
      }
    }

    std::vector<int32_t> rev_order;
    rev_order.reserve(num_insts);
    std::vector<int32_t> dirty_ready;
    std::vector<uint8_t> is_dirty(num_insts, 0);

    while (!ready_queue.empty()) {
      auto best_it = std::prev(ready_queue.end());
      int32_t best_id = best_it->second;
      ready_queue.erase(best_it);
      ready_iters[best_id].reset();
      rev_order.push_back(best_id);

      // Mark operand values of best_id as live before best_id, and re-score any
      // ready instructions that also read those values.
      for (ValueIndex val : AccountedUses(buffer_uses_[best_id])) {
        if (!live_after[val]) {
          live_after[val] = 1;
          for (int32_t reader_id : value_readers_[val]) {
            if (ready_iters[reader_id].has_value() && !is_dirty[reader_id]) {
              is_dirty[reader_id] = 1;
              dirty_ready.push_back(reader_id);
            }
          }
        }
      }
      for (int32_t reader_id : dirty_ready) {
        is_dirty[reader_id] = 0;
        auto old_it = *ready_iters[reader_id];
        ReversePriority new_prio = get_reverse_priority(reader_id);
        if (new_prio != old_it->first) {
          ready_queue.erase(old_it);
          ready_iters[reader_id] = ready_queue.emplace(new_prio, reader_id);
        }
      }
      dirty_ready.clear();

      auto update_succ_count = [&](const HloInstruction* pred) {
        int32_t pred_id = inst_id_.at(pred);
        int32_t remaining = --unscheduled_succ_count[pred_id];
        CHECK_GE(remaining, 0);
        if (remaining == 0) {
          add_to_reverse_ready(pred_id);
        }
      };
      const HloInstruction* best_inst = topo_[best_id];
      for (const HloInstruction* op : best_inst->unique_operands()) {
        update_succ_count(op);
      }
      for (const HloInstruction* pred : best_inst->control_predecessors()) {
        update_succ_count(pred);
      }
    }
    CHECK_EQ(rev_order.size(), num_insts);

    // Reverse into forward execution order.
    std::vector<int32_t> initial_order(rev_order.rbegin(), rev_order.rend());
    std::vector<int32_t> order_pos(num_insts, 0);
    for (int32_t pos = 0; pos < num_insts; ++pos) {
      order_pos[initial_order[pos]] = pos;
    }

    // Phase 2: Forward pull-early pass. Walk initial_order, emitting ready
    // instructions early whenever they strictly free more bytes than they
    // define.
    std::vector<UseCount> unscheduled_use_count(values_.size(), 0);
    for (int32_t id = 0; id < num_insts; ++id) {
      for (ValueIndex val : AllUses(buffer_uses_[id])) {
        ++unscheduled_use_count[val];
      }
    }
    for (ValueIndex val : AllUses(live_out_)) {
      ++unscheduled_use_count[val];
    }

    std::vector<int32_t> unscheduled_pred_count(num_insts, 0);
    for (int32_t id = 0; id < num_insts; ++id) {
      const HloInstruction* inst = topo_[id];
      for (const HloInstruction* user : inst->users()) {
        ++unscheduled_pred_count[inst_id_.at(user)];
      }
      for (const HloInstruction* succ : inst->control_successors()) {
        ++unscheduled_pred_count[inst_id_.at(succ)];
      }
    }

    auto pull_early_score = [&](int32_t id) -> std::optional<int64_t> {
      const HloInstruction* inst = topo_[id];
      const HloOpcode opcode = inst->opcode();
      if (opcode == HloOpcode::kOutfeed && !inst->outfeed_config().empty()) {
        return std::numeric_limits<int64_t>::max();
      }
      if (opcode == HloOpcode::kInfeed && !inst->infeed_config().empty()) {
        return std::nullopt;
      }
      int64_t freed_bytes = 0;
      for (ValueIndex val : AccountedUses(buffer_uses_[id])) {
        if (unscheduled_use_count[val] == 1) {
          freed_bytes += value_sizes_[val];
        }
      }
      const int64_t delta = freed_bytes - bytes_defined_[id];
      if (delta > 0) {
        return delta;
      }
      return std::nullopt;
    };

    std::vector<uint8_t> is_ready(num_insts, 0);
    std::vector<uint8_t> is_scheduled(num_insts, 0);
    std::multimap<PullPriority, int32_t> pull_queue;
    std::vector<std::optional<std::multimap<PullPriority, int32_t>::iterator>>
        pull_iters(num_insts);

    for (int32_t id = 0; id < num_insts; ++id) {
      if (unscheduled_pred_count[id] == 0) {
        is_ready[id] = 1;
        if (std::optional<int64_t> score = pull_early_score(id);
            score.has_value()) {
          pull_iters[id] =
              pull_queue.emplace(PullPriority{*score, -order_pos[id]}, id);
        }
      }
    }

    HloInstructionSequence schedule;
    int32_t next_idx = 0;
    for (int32_t step = 0; step < num_insts; ++step) {
      int32_t best_id;
      if (!pull_queue.empty()) {
        auto best_it = std::prev(pull_queue.end());
        best_id = best_it->second;
        pull_queue.erase(best_it);
        pull_iters[best_id].reset();
      } else {
        while (is_scheduled[initial_order[next_idx]]) {
          ++next_idx;
        }
        best_id = initial_order[next_idx++];
        CHECK(is_ready[best_id]);
      }

      is_scheduled[best_id] = 1;
      schedule.push_back(topo_[best_id]);

      for (ValueIndex val : AllUses(buffer_uses_[best_id])) {
        UseCount& count = unscheduled_use_count[val];
        CHECK_GT(count, 0);
        --count;
        if (count == 1) {
          for (int32_t reader_id : value_readers_[val]) {
            if (is_ready[reader_id] && !is_scheduled[reader_id] &&
                !is_dirty[reader_id]) {
              is_dirty[reader_id] = 1;
              dirty_ready.push_back(reader_id);
            }
          }
        }
      }

      auto update_pred_count = [&](const HloInstruction* child) {
        int32_t child_id = inst_id_.at(child);
        int32_t remaining = --unscheduled_pred_count[child_id];
        CHECK_GE(remaining, 0);
        if (remaining == 0) {
          is_ready[child_id] = 1;
          if (!is_dirty[child_id]) {
            is_dirty[child_id] = 1;
            dirty_ready.push_back(child_id);
          }
        }
      };
      const HloInstruction* best_inst = topo_[best_id];
      for (const HloInstruction* user : best_inst->users()) {
        update_pred_count(user);
      }
      for (const HloInstruction* succ : best_inst->control_successors()) {
        update_pred_count(succ);
      }

      for (int32_t id : dirty_ready) {
        is_dirty[id] = 0;
        if (is_scheduled[id]) {
          continue;
        }
        std::optional<int64_t> score = pull_early_score(id);
        if (score.has_value()) {
          PullPriority new_prio{*score, -order_pos[id]};
          if (pull_iters[id].has_value()) {
            if ((*pull_iters[id])->first != new_prio) {
              pull_queue.erase(*pull_iters[id]);
              pull_iters[id] = pull_queue.emplace(new_prio, id);
            }
          } else {
            pull_iters[id] = pull_queue.emplace(new_prio, id);
          }
        } else if (pull_iters[id].has_value()) {
          pull_queue.erase(*pull_iters[id]);
          pull_iters[id].reset();
        }
      }
      dirty_ready.clear();
    }

    CHECK_EQ(schedule.size(), num_insts);
    return schedule;
  }

  HloComputation* computation_;
  const BufferValue::SizeFunction* absl_nonnull size_function_;

  std::vector<HloInstruction*> topo_;
  absl::flat_hash_map<const HloInstruction*, int32_t> inst_id_;

  std::vector<const HloValue*> values_;
  std::vector<int64_t> value_sizes_;
  std::vector<ValueIndex> value_index_pool_;
  std::vector<UseRange> buffer_uses_;
  UseRange live_out_;

  std::vector<int64_t> bytes_defined_;
  std::vector<ValueIndex> defined_value_pool_;
  std::vector<std::pair<int64_t, int64_t>> defined_ranges_;
  std::vector<std::vector<int32_t>> value_readers_;
};

int64_t SumBufferSizes(const HloInstruction* hlo, const HloValueSet& value_set,
                       const BufferValue::SizeFunction& size_function) {
  int64_t size = 0;
  for (const HloValue* value : value_set.values()) {
    if (value->instruction() == hlo) {
      size += size_function(*value);
    }
  }
  return size;
}

}  // namespace

absl::StatusOr<HloSchedule> ComputationSchedulerAlgorithm::Run(
    HloModule* module, const HloAliasAnalysis& alias_analysis,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    int64_t* peak_memory) const {
  HloSchedule schedule(module);
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    if (!computation->IsFusionComputation()) {
      ABSL_ASSIGN_OR_RETURN(HloInstructionSequence computation_sequence,
                            Run(computation, alias_analysis));
      if (postprocessor_) {
        computation_sequence = postprocessor_(computation_sequence);
      }
      schedule.set_sequence(computation, std::move(computation_sequence));
    }
  }
  if (peak_memory) {
    ABSL_ASSIGN_OR_RETURN(*peak_memory, HeapSimulator::MinimumMemoryForModule(
                                            schedule, alias_analysis,
                                            alias_info_, size_function_));
  }
  return schedule;
}

absl::StatusOr<HloInstructionSequence> DFSMemoryScheduler::Run(
    HloComputation* computation, const HloAliasAnalysis& alias_analysis) const {
  // These variables are a hack to prevent overflows.
  int64_t cumulative_total_size = 0;
  int64_t total_hlos = computation->instruction_count();
  struct Stats {
    // Transitively includes the count of all nodes that lead to it.
    int64_t extra_users = 0;
    // Transitively includes the sizes of all nodes that lead to it.
    int64_t total_sizes = 0;
  };
  absl::flat_hash_map<const HloInstruction*, Stats> stats_map;
  stats_map.reserve(computation->instruction_count());

  for (const HloInstruction* hlo : computation->MakeInstructionPostOrder()) {
    auto& stats = stats_map[hlo];
    if (ListScheduler::IgnoreInstruction(*hlo)) {
      continue;
    }
    // This ordering is based on DFS post-order, with a heuristic to decide
    // which operand to visit first.  The heuristic is based on 'extra_users',
    // which is simply users-1 for each instruction.  By subtracting 1, we're
    // saying that instructions with no users or a single user don't count;
    // instructions with lots of fan-out will be visited earlier.
    stats.extra_users = hlo->users().empty() ? 0 : hlo->users().size() - 1;
    HloValueSet value_set =
        alias_analysis.dataflow_analysis().GetFlattenedValueSet(hlo);
    int64_t logical_buffer_size =
        SumBufferSizes(hlo, value_set, *size_function_);
    stats.total_sizes = logical_buffer_size;
    cumulative_total_size += logical_buffer_size;
    absl::flat_hash_set<const HloInstruction*> unique_operands(
        hlo->operands().begin(), hlo->operands().end());
    for (const HloInstruction* operand : unique_operands) {
      auto& operand_stats = stats_map.at(operand);
      stats.extra_users += operand_stats.extra_users;
      stats.total_sizes += operand_stats.total_sizes;
    }
    // stats.total_sizes transitively includes the sizes of all nodes that
    // lead to it. But computation is a DAG, so we are double-counting nodes,
    // which can lead to overflows for large programs.
    // cumulative_total_size caps the size to prevent overflows.
    // Same for total_hlos: it prevents overflows on very large and branchy
    // models, where the number of paths is exponential to the number of nodes.
    // NOTE(dimvar): this is quite ugly and should be changed. It's unclear
    // why we care about transitive sizes; when scheduling a node, its input
    // and output buffers should be all that matters, not its "history".
    stats.total_sizes = std::min(stats.total_sizes, cumulative_total_size);
    stats.extra_users = std::min(stats.extra_users, total_hlos);
  }
  CHECK_EQ(stats_map.size(), computation->instruction_count());

  // Construct a total order based on DFS post-order, visiting operands in
  // decreasing cumulative extra user order, and next by cumulative size, with a
  // tiebreaker by name for determinism.
  HloInstructionSequence sequence;
  FunctionVisitor visitor([&sequence](HloInstruction* hlo) {
    sequence.push_back(hlo);
    return absl::OkStatus();
  });
  visitor.ReserveVisitStates(computation->instruction_count());
  ABSL_RETURN_IF_ERROR(computation->AcceptWithOperandOrder(
      &visitor, [&stats_map](const HloInstruction* a, const HloInstruction* b) {
        auto& stats_a = stats_map.at(a);
        auto& stats_b = stats_map.at(b);
        if (stats_a.extra_users != stats_b.extra_users) {
          return stats_a.extra_users > stats_b.extra_users;
        }
        if (stats_a.total_sizes != stats_b.total_sizes) {
          return stats_a.total_sizes > stats_b.total_sizes;
        }
        return a->name() < b->name();
      }));
  CHECK_EQ(sequence.size(), computation->instruction_count());
  return sequence;
}

absl::StatusOr<HloInstructionSequence> BFScheduler::Run(
    HloComputation* computation, const HloAliasAnalysis& alias_analysis) const {
  // Index of HloInstruction in the `computation`.
  absl::flat_hash_map<const HloInstruction*, int64_t> inst_index;

  // Pending dependencies for each instruction. Indexed by `inst_index`.
  std::vector<int64_t> inst_deps(computation->instruction_count(), 0);

  // BFS queue.
  std::queue<HloInstruction*> ready_queue;

  // Drops the pending counter for `inst` and pushes it to the ready queue if
  // it is ready.
  auto update_queue = [&](HloInstruction* inst) {
    int64_t index = inst_index.at(inst);
    CHECK_GE(--inst_deps[index], 0);
    if (inst_deps[index] == 0) {
      ready_queue.push(inst);
    }
  };

  // Initialize ready queue with instructions that have no incoming edges.
  for (HloInstruction* inst : computation->instructions()) {
    size_t index = inst_index.size();
    inst_index[inst] = index;
    inst_deps[index] =
        inst->unique_operands().size() + inst->control_predecessors().size();
    if (inst_deps[index] == 0) {
      ready_queue.push(inst);
    }
  }

  // Build the schedule by visiting the ready queue in BFS order.
  HloInstructionSequence sequence;
  while (!ready_queue.empty()) {
    HloInstruction* inst = ready_queue.front();
    ready_queue.pop();

    for (HloInstruction* user : inst->users()) {
      update_queue(user);
    }
    for (HloInstruction* succ : inst->control_successors()) {
      update_queue(succ);
    }

    sequence.push_back(inst);
  }

  CHECK_EQ(sequence.size(), computation->instruction_count());
  return sequence;
}

absl::StatusOr<HloInstructionSequence> ListMemoryScheduler::Run(
    HloComputation* computation, const HloAliasAnalysis& alias_analysis) const {
  return ListScheduler::Run(computation, alias_analysis, size_function_);
}

absl::StatusOr<HloInstructionSequence> ReverseListMemoryScheduler::Run(
    HloComputation* computation, const HloAliasAnalysis& alias_analysis) const {
  return ReverseListScheduler::Run(computation, alias_analysis, size_function_);
}

absl::StatusOr<HloInstructionSequence> PostOrderScheduler::Run(
    HloComputation* computation, const HloAliasAnalysis& alias_analysis) const {
  return HloInstructionSequence(computation->MakeInstructionPostOrder());
}

absl::StatusOr<HloSchedule> DefaultMemoryScheduler::Run(
    HloModule* module, const HloAliasAnalysis& alias_analysis,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    int64_t* peak_memory) const {
  // We try a few schedulers and choose whichever returns a lower min-memory,
  // not accounting for fragmentation.
  // - List is a scheduler that uses greedy heuristics.
  // - DFS visits HLOs in postorder, with a heuristic to decide the order of
  //   children.
  // - Postorder does not use any heuristics.
  // - ReverseList runs the list heuristic backwards from the root with a
  //   forward pull-early pass, avoiding deferring multi-step memory-freeing
  //   subgraphs such as weight gradients.
  // List wins for most of our benchmarks; postorder-based schedulers win for
  // some RNNs, and reverse-list wins when forward greedy heuristics defer
  // multi-step memory-freeing subgraphs.
  MemorySchedulerMetrics memory_scheduler_metrics;
  int64_t list_memory;
  ABSL_ASSIGN_OR_RETURN(HloSchedule list_sequence,
                        list_scheduler_.Run(module, alias_analysis,
                                            execution_threads, &list_memory));
  MetricsForSingleMemoryScheduler* list_metrics =
      memory_scheduler_metrics.add_schedulers();
  list_metrics->set_type(MemorySchedulerProto::LIST);
  list_metrics->set_peak_memory(list_memory);
  list_metrics->set_valid_schedule(true);
  VLOG(2) << "Min-memory list sequence: " << HumanReadableNumBytes(list_memory);

  int64_t dfs_memory;
  ABSL_ASSIGN_OR_RETURN(HloSchedule dfs_sequence,
                        dfs_scheduler_.Run(module, alias_analysis,
                                           execution_threads, &dfs_memory));
  MetricsForSingleMemoryScheduler* dfs_metrics =
      memory_scheduler_metrics.add_schedulers();
  dfs_metrics->set_type(MemorySchedulerProto::DFS);
  dfs_metrics->set_peak_memory(dfs_memory);
  dfs_metrics->set_valid_schedule(true);
  VLOG(2) << "Min-memory dfs sequence: " << HumanReadableNumBytes(dfs_memory);

  int64_t post_order_memory;
  ABSL_ASSIGN_OR_RETURN(
      HloSchedule post_order_sequence,
      post_order_scheduler_.Run(module, alias_analysis, execution_threads,
                                &post_order_memory));
  MetricsForSingleMemoryScheduler* post_order_metrics =
      memory_scheduler_metrics.add_schedulers();
  post_order_metrics->set_type(MemorySchedulerProto::POST_ORDER);
  post_order_metrics->set_peak_memory(post_order_memory);
  post_order_metrics->set_valid_schedule(true);
  VLOG(2) << "Min-memory post order sequence: "
          << HumanReadableNumBytes(post_order_memory);

  int64_t reverse_list_memory;
  ABSL_ASSIGN_OR_RETURN(
      HloSchedule reverse_list_sequence,
      reverse_list_scheduler_.Run(module, alias_analysis, execution_threads,
                                  &reverse_list_memory));
  MetricsForSingleMemoryScheduler* reverse_list_metrics =
      memory_scheduler_metrics.add_schedulers();
  reverse_list_metrics->set_type(MemorySchedulerProto::REVERSE_LIST);
  reverse_list_metrics->set_peak_memory(reverse_list_memory);
  reverse_list_metrics->set_valid_schedule(true);
  VLOG(2) << "Min-memory reverse list sequence: "
          << HumanReadableNumBytes(reverse_list_memory);

  HloSchedule* selected_sequence;
  auto min_memory = std::min(
      {dfs_memory, post_order_memory, list_memory, reverse_list_memory});
  if (peak_memory) {
    *peak_memory = min_memory;
  }

  if (min_memory == list_memory) {
    VLOG(2) << "Chose min-memory list sequence: "
            << HumanReadableNumBytes(list_memory);
    selected_sequence = &list_sequence;
    memory_scheduler_metrics.set_selected_scheduler_idx(0);
  } else if (min_memory == dfs_memory) {
    VLOG(2) << "Chose min-memory dfs sequence: "
            << HumanReadableNumBytes(dfs_memory);
    selected_sequence = &dfs_sequence;
    memory_scheduler_metrics.set_selected_scheduler_idx(1);
  } else if (min_memory == post_order_memory) {
    VLOG(2) << "Chose min-memory post_order sequence: "
            << HumanReadableNumBytes(post_order_memory);
    selected_sequence = &post_order_sequence;
    memory_scheduler_metrics.set_selected_scheduler_idx(2);
  } else {
    VLOG(2) << "Chose min-memory reverse_list sequence: "
            << HumanReadableNumBytes(reverse_list_memory);
    selected_sequence = &reverse_list_sequence;
    memory_scheduler_metrics.set_selected_scheduler_idx(3);
  }

  if (auto status =
          module->metadata()->set_custom_metadata(memory_scheduler_metrics);
      !status.ok()) {
    if (absl::IsNotFound(status)) {
      // There is no currently running pass to attach the metrics to. This is
      // expected: ScheduleModule is also invoked outside of an HloPassPipeline,
      // e.g. by GpuCompiler::CompileToBackendResult via ScheduleGpuModule.
      VLOG(2) << "not recording memory scheduler metrics: " << status;
    } else {
      LOG(WARNING) << "failed to set custom metadata: " << status;
    }
  }

  return *selected_sequence;
}

absl::StatusOr<HloSchedule> ScheduleModule(
    HloModule* module, const ModuleSchedulerAlgorithm& algorithm,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    int64_t* peak_memory) {
  tsl::profiler::ScopedAnnotation annotation([&] {
    return absl::StrFormat("XlaMemoryScheduler:#module=%s,program_id=%d#",
                           module->name(), module->unique_id());
  });
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                        HloAliasAnalysis::Run(module, algorithm.alias_info()));

  ABSL_ASSIGN_OR_RETURN(
      HloSchedule schedule,
      algorithm.Run(module, *alias_analysis, execution_threads, peak_memory));

  ABSL_RETURN_IF_ERROR(schedule.Verify());

  return schedule;
}

absl::StatusOr<HloSchedule> ScheduleModule(
    HloModule* module, const AliasInfo* alias_info,
    BufferValue::SizeFunction size_function,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    int64_t* peak_memory) {
  return ScheduleModule(
      module, DefaultMemoryScheduler(alias_info, std::move(size_function)),
      execution_threads, peak_memory);
}

absl::StatusOr<bool> HloMemoryScheduler::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  ABSL_ASSIGN_OR_RETURN(HloSchedule schedule,
                        ScheduleModule(module, *algorithm_, execution_threads));
  ABSL_RETURN_IF_ERROR(module->set_schedule(std::move(schedule)));
  return true;
}

absl::StatusOr<bool> HloTrivialScheduler::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  HloSchedule schedule(module);
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    if (!computation->IsFusionComputation()) {
      HloInstructionSequence& computation_sequence =
          schedule.GetOrCreateSequence(computation);
      FunctionVisitor visitor(
          [&computation_sequence](HloInstruction* instruction) {
            computation_sequence.push_back(instruction);
            return absl::OkStatus();
          });
      visitor.ReserveVisitStates(computation->instruction_count());
      ABSL_RETURN_IF_ERROR(computation->Accept(&visitor));
    }
  }
  ABSL_RETURN_IF_ERROR(module->set_schedule(std::move(schedule)));
  return true;
}

absl::StatusOr<bool> HloDescheduler::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = module->has_schedule();
  module->clear_schedule();
  return changed;
}

}  // namespace xla
