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

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
namespace op = xla::testing::opcode_matchers;

using AllGatherConcatReorderTest = HloHardwareIndependentTestBase;

TEST_F(AllGatherConcatReorderTest, ReordersCompatibleCrossReplicaAllGathers) {
  // Reproducer for issue #56488: concatenating two axis-0 all-gathers along
  // axis 1 should concatenate the local shards first and run one all-gather.
  constexpr absl::string_view kHlo = R"(
HloModule m, replica_count=2

ENTRY main {
  x = bf16[2048,4096] parameter(0)
  y = bf16[2048,4096] parameter(1)
  ag_x = bf16[4096,4096] all-gather(x), replica_groups={{0,1}}, dimensions={0}
  ag_y = bf16[4096,4096] all-gather(y), replica_groups={{0,1}}, dimensions={0}
  ROOT out = bf16[4096,8192] concatenate(ag_x, ag_y), dimensions={1}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(AllGatherConcatReorder().Run(module.get()), IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::AllGather(op::Concatenate(op::Parameter(0),
                                                  op::Parameter(1))));
  const auto* ag = Cast<HloAllGatherInstruction>(root);
  EXPECT_EQ(ag->all_gather_dimension(), 0);
  EXPECT_FALSE(ag->channel_id().has_value());
  EXPECT_EQ(root->operand(0)->concatenate_dimension(), 1);
  EXPECT_EQ(root->operand(0)->shape().dimensions(0), 2048);
  EXPECT_EQ(root->operand(0)->shape().dimensions(1), 8192);
}

TEST_F(AllGatherConcatReorderTest,
       ReordersThreeCrossPartitionAllGathersWithChannelIds) {
  constexpr absl::string_view kHlo = R"(
HloModule m, num_partitions=2

ENTRY main {
  x = f32[4,8,16] parameter(0)
  y = f32[4,8,32] parameter(1)
  z = f32[4,8,16] parameter(2)
  ag_x = f32[4,16,16] all-gather(x), channel_id=1, replica_groups={{0,1}},
      dimensions={1}, use_global_device_ids=true
  ag_y = f32[4,16,32] all-gather(y), channel_id=2, replica_groups={{0,1}},
      dimensions={1}, use_global_device_ids=true
  ag_z = f32[4,16,16] all-gather(z), channel_id=3, replica_groups={{0,1}},
      dimensions={1}, use_global_device_ids=true
  ROOT out = f32[4,16,64] concatenate(ag_x, ag_y, ag_z), dimensions={2}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(AllGatherConcatReorder().Run(module.get()), IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::AllGather(op::Concatenate(
                        op::Parameter(0), op::Parameter(1), op::Parameter(2))));
  const auto* ag = Cast<HloAllGatherInstruction>(root);
  EXPECT_EQ(ag->all_gather_dimension(), 1);
  EXPECT_TRUE(ag->channel_id().has_value());
  EXPECT_TRUE(ag->use_global_device_ids());
  EXPECT_EQ(root->operand(0)->shape().dimensions(1), 8);
  EXPECT_EQ(root->operand(0)->shape().dimensions(2), 64);
}

TEST_F(AllGatherConcatReorderTest, DoesNotReorderSameDimension) {
  constexpr absl::string_view kHlo = R"(
HloModule m, replica_count=2

ENTRY main {
  x = f32[4,8] parameter(0)
  y = f32[4,8] parameter(1)
  ag_x = f32[8,8] all-gather(x), replica_groups={{0,1}}, dimensions={0}
  ag_y = f32[8,8] all-gather(y), replica_groups={{0,1}}, dimensions={0}
  ROOT out = f32[16,8] concatenate(ag_x, ag_y), dimensions={0}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(AllGatherConcatReorder().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(AllGatherConcatReorderTest, DoesNotReorderDuplicateAllGatherOperand) {
  constexpr absl::string_view kHlo = R"(
HloModule m, replica_count=2

ENTRY main {
  x = f32[4,8] parameter(0)
  ag_x = f32[8,8] all-gather(x), replica_groups={{0,1}}, dimensions={0}
  ROOT out = f32[8,16] concatenate(ag_x, ag_x), dimensions={1}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(AllGatherConcatReorder().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(AllGatherConcatReorderTest, DoesNotReorderMultiUseAllGather) {
  constexpr absl::string_view kHlo = R"(
HloModule m, replica_count=2

ENTRY main {
  x = f32[4,8] parameter(0)
  y = f32[4,8] parameter(1)
  ag_x = f32[8,8] all-gather(x), replica_groups={{0,1}}, dimensions={0}
  ag_y = f32[8,8] all-gather(y), replica_groups={{0,1}}, dimensions={0}
  cat = f32[8,16] concatenate(ag_x, ag_y), dimensions={1}
  ROOT out = (f32[8,16], f32[8,8]) tuple(cat, ag_x)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(AllGatherConcatReorder().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(AllGatherConcatReorderTest, DoesNotReorderMismatchedReplicaGroups) {
  constexpr absl::string_view kHlo = R"(
HloModule m, replica_count=4

ENTRY main {
  x = f32[4,8] parameter(0)
  y = f32[4,8] parameter(1)
  ag_x = f32[8,8] all-gather(x), replica_groups={{0,1},{2,3}}, dimensions={0}
  ag_y = f32[8,8] all-gather(y), replica_groups={{0,2},{1,3}}, dimensions={0}
  ROOT out = f32[8,16] concatenate(ag_x, ag_y), dimensions={1}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(AllGatherConcatReorder().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(AllGatherConcatReorderTest, DoesNotReorderConstrainedLayout) {
  constexpr absl::string_view kHlo = R"(
HloModule m, replica_count=2

ENTRY main {
  x = f32[4,8] parameter(0)
  y = f32[4,8] parameter(1)
  ag_x = f32[8,8] all-gather(x), replica_groups={{0,1}}, dimensions={0},
      constrain_layout=true
  ag_y = f32[8,8] all-gather(y), replica_groups={{0,1}}, dimensions={0},
      constrain_layout=true
  ROOT out = f32[8,16] concatenate(ag_x, ag_y), dimensions={1}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(AllGatherConcatReorder().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(AllGatherConcatReorderTest,
       DoesNotReorderMismatchedChannelOrGlobalDeviceIds) {
  constexpr absl::string_view kHlo = R"(
HloModule m, replica_count=2

ENTRY main {
  x = f32[4,8] parameter(0)
  y = f32[4,8] parameter(1)
  ag_x = f32[8,8] all-gather(x), channel_id=1, replica_groups={{0,1}},
      dimensions={0}
  ag_y = f32[8,8] all-gather(y), replica_groups={{0,1}}, dimensions={0}
  ROOT out = f32[8,16] concatenate(ag_x, ag_y), dimensions={1}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(AllGatherConcatReorder().Run(module.get()), IsOkAndHolds(false));
}

}  // namespace
}  // namespace xla
