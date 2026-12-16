# SPDX-FileCopyrightText: 2025 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: cwsandbox-client
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from typing import ClassVar as _ClassVar

DESCRIPTOR: _descriptor.FileDescriptor

class ResourceScope(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    RESOURCE_SCOPE_UNSPECIFIED: _ClassVar[ResourceScope]
    RESOURCE_SCOPE_TENANT_ORG: _ClassVar[ResourceScope]
    RESOURCE_SCOPE_USER: _ClassVar[ResourceScope]
RESOURCE_SCOPE_UNSPECIFIED: ResourceScope
RESOURCE_SCOPE_TENANT_ORG: ResourceScope
RESOURCE_SCOPE_USER: ResourceScope
