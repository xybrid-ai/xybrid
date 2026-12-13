#pragma once

#include <utility>
#include <stdexcept>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>


namespace xybrid {
// Holds the payload between JS and native
class XybridByteStore { 
    public:
    // Copies `size` bytes starting at `data` and returns a ticket for them.
    std::string put(const uint8_t *data, size_t size);

    // Keeps `bytes` (already the caller's own copy) and returns a ticket for them.
    std::string put(std::vector<uint8_t> bytes);

    // Returns the bytes for `ticket` and forgets them. Throws if the ticket is unknown.
    std::vector<uint8_t> take(const std::string &ticket);
    
    // Forgets `ticket` without reading it. Does nothing if it is unknown.
    void discard(const std::string &ticket);
    
    // Forgets every ticket. Called when the JS app reloads.
    void clear();
    
    private:
    std::mutex mutex_;
    std::unordered_map<std::string, std::vector<uint8_t>> entries_;
    uint64_t next_id_ = 1;
};

}   // namespace xybrid
