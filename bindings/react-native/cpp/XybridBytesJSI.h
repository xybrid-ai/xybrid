#pragma once

#include <jsi/jsi.h>
#include <memory>
#include "XybridByteStore.h"


namespace xybrid{
    void installXybridBytes(facebook::jsi::Runtime &rt, std::shared_ptr<xybrid::XybridByteStore> store);
}
