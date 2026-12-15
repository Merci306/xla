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

#include "xla/hlo/analysis/tiling/anchor_tiling_options.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <initializer_list>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/xla.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

TEST(AnchorTilingOptionsTest, ParsesValidOptions) {
  DebugOptions debug_options;
  EXPECT_THAT(ValidateAnchorTilingOptions(
                  debug_options.xla_experimental_anchor_tiling_options()),
              IsOk());
  EXPECT_THAT(ParseAnchorTilingOptions(debug_options),
              IsOkAndHolds(AnchorTilingOptions{.all = false}));

  for (const auto& [value, expected] :
       std::initializer_list<std::pair<const char*, bool>>{
           {"true", true}, {"false", false}, {"1", true}, {"0", false}}) {
    (*debug_options.mutable_xla_experimental_anchor_tiling_options())["all"] =
        value;
    EXPECT_THAT(ValidateAnchorTilingOptions(
                    debug_options.xla_experimental_anchor_tiling_options()),
                IsOk())
        << value;
    EXPECT_THAT(ParseAnchorTilingOptions(debug_options),
                IsOkAndHolds(AnchorTilingOptions{.all = expected}))
        << value;
  }
}

TEST(AnchorTilingOptionsTest, UnknownKeyReturnsInvalidArgument) {
  DebugOptions debug_options;
  (*debug_options
        .mutable_xla_experimental_anchor_tiling_options())["unknown_key"] =
      "true";
  EXPECT_THAT(
      ValidateAnchorTilingOptions(
          debug_options.xla_experimental_anchor_tiling_options()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                     HasSubstr("unknown_key"))));
  EXPECT_THAT(
      ParseAnchorTilingOptions(debug_options),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                     HasSubstr("unknown_key"))));
}

TEST(AnchorTilingOptionsTest, InvalidBoolReturnsInvalidArgument) {
  for (const char* value : {"invalid", ""}) {
    DebugOptions debug_options;
    (*debug_options.mutable_xla_experimental_anchor_tiling_options())["all"] =
        value;
    EXPECT_THAT(
        ValidateAnchorTilingOptions(
            debug_options.xla_experimental_anchor_tiling_options()),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                       HasSubstr("Invalid boolean value"))))
        << value;
    EXPECT_THAT(
        ParseAnchorTilingOptions(debug_options),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                       HasSubstr("Invalid boolean value"))))
        << value;
  }
}

TEST(AnchorTilingOptionsTest, MultipleEntriesProcessedInSortedOrder) {
  DebugOptions debug_options;
  auto* options =
      debug_options.mutable_xla_experimental_anchor_tiling_options();
  (*options)["all"] = "true";
  (*options)["z_unknown"] = "true";
  (*options)["b_unknown"] = "true";
  EXPECT_THAT(
      ValidateAnchorTilingOptions(*options),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                     HasSubstr("b_unknown"))));
  EXPECT_THAT(
      ParseAnchorTilingOptions(debug_options),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                     HasSubstr("b_unknown"))));
}

}  // namespace
}  // namespace xla
