#include <stdexcept>
#include <utility>

#include "XybridByteStore.h"

namespace xybrid {

    std::string XybridByteStore::put(const uint8_t *data, size_t size){
        // Copy the buffer outside the lock
        return put(std::vector<uint8_t>(data, data + size));
    }

    std::string XybridByteStore::put(std::vector<uint8_t> buffer){
        // Lock the mutex
        std::lock_guard<std::mutex> lock(mutex_);
        
        // create a ticket id
        std::string ticket_id = "bytes:" + std::to_string(next_id_++);

        // move the vector into entries under that ticket
        entries_[ticket_id] = std::move(buffer);

        return ticket_id;
    }

    std::vector<uint8_t> XybridByteStore::take(const std::string &ticket){
        std::lock_guard<std::mutex> lock(mutex_);

        // search for an entry
        auto it = entries_.find(ticket);
        
        if( it != entries_.end() ){
            // we have found the ticket
            std::vector<uint8_t> buffer = std::move(it->second);

            // remove the entry so it can't be used again
            entries_.erase(it);

            return buffer;
        }

        throw std::out_of_range("ticket id not found in the entry store");
    }

    void XybridByteStore::discard(const std::string &ticket){
        std::lock_guard<std::mutex> lock(mutex_);

        entries_.erase(ticket);
    }

    void XybridByteStore::clear(){
        std::lock_guard<std::mutex> lock(mutex_);
        
        entries_.clear();
    }
}
