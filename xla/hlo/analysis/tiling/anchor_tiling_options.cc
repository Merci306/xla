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

#include <string>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/map.h"
#include "xla/tsl/util/sorted_range.h"
#include "xla/xla.pb.h"

namespace xla {
namespace {

absl::StatusOr<bool> ParseBoolOption(absl::string_view key,
                                     absl::string_view value) {
  bool parsed = false;
  if (absl::SimpleAtob(value, &parsed)) {
    return parsed;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Invalid boolean value '", value,
      "' for xla_experimental_anchor_tiling_options key '", key, "'."));
}

absl::StatusOr<AnchorTilingOptions> ParseAnchorTilingOptionsMap(
    const google::protobuf::Map<std::string, std::string>& options) {
  AnchorTilingOptions parsed;
  for (const auto& [key, value] : tsl::SortedRange(options)) {
    if (key == "all") {
      ABSL_ASSIGN_OR_RETURN(parsed.all, ParseBoolOption(key, value));
    } else {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unknown xla_experimental_anchor_tiling_options key: '", key, "'."));
    }
  }
  return parsed;
}

}  // namespace

absl::Status ValidateAnchorTilingOptions(
    const google::protobuf::Map<std::string, std::string>& options) {
  return ParseAnchorTilingOptionsMap(options).status();
}

absl::StatusOr<AnchorTilingOptions> ParseAnchorTilingOptions(
    const DebugOptions& debug_options) {
  return ParseAnchorTilingOptionsMap(
      debug_options.xla_experimental_anchor_tiling_options());
}

}  // namespace xla
