#include <cassert>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "XybridByteStore.h"

// Test for the same bytes returned
static void test_bytes_returned(){
    xybrid::XybridByteStore store;
    
    std::vector<uint8_t> data = {1, 2, 3, 4, 5};
    
    std::string ticket = store.put(data.data(), data.size());
    auto bytes = store.take(ticket);

    assert(bytes == data);
}

// Test for empty buffers
static void test_empty_buffers(){
    xybrid::XybridByteStore store;
    std::string ticket = store.put(nullptr, 0);
    std::vector<uint8_t> empty = store.take(ticket);
    assert(empty.empty());
}

// Test for extracting the same buffer
static void test_same_buffer_extract(){
    xybrid::XybridByteStore store;
    std::vector<uint8_t> data = {1, 2, 3, 4, 5};
    bool threw = false;
    std::string ticket = store.put(data.data(), data.size());
    store.take(ticket);
    try {
        store.take(ticket);
    }
    catch (const std::out_of_range &){
        threw = true;
    }
    assert(threw);
}

// Test discard a ticket that's already been taken
static void test_discard_taken_ticket(){
    xybrid::XybridByteStore store;
    std::vector<uint8_t> data = {1, 2, 3, 4, 5};

    std::string ticket = store.put(data.data(), data.size());
    store.take(ticket);
    store.discard(ticket);
}

// Test for take and discard
static void test_discarded_ticket() {
    xybrid::XybridByteStore store;
    std::vector<uint8_t> data = {1, 2, 3, 4, 5};
    bool threw = false;
    std::string ticket = store.put(data.data(), data.size());
    store.discard(ticket);
    try{
        store.take(ticket);
    }
    catch(const std::out_of_range&) {
        threw = true;
    }
    assert(threw);
}

// Test for uniqueness of tickets after clearing the store
static void test_ticket_uniqueness(){
    xybrid::XybridByteStore store;
    bool threw = false;

    std::vector<uint8_t> data = {1, 2, 3, 4, 5};
    std::string ticket1 = store.put(data.data(), data.size());
    store.clear();

    try{
        store.take(ticket1);
    } catch(const std::out_of_range&) {
        threw = true;
    }

    assert(threw);

    std::string ticket2 = store.put(data.data(), data.size());

    assert(ticket1 != ticket2);
}

// Test for a view of data input
static void test_view_data_input(){
    xybrid::XybridByteStore store;
 
    std::vector<uint8_t> data = {1, 2, 3, 4, 5};
    
    std::string ticket = store.put(data.data() + 1, 3);
    std::vector<uint8_t> bytes = store.take(ticket);

    assert(bytes == std::vector<uint8_t>({2, 3, 4}));
}

// Test for large buffers
static void test_large_buffers(){
    xybrid::XybridByteStore store;

    std::vector<uint8_t> big(8 * 1024 * 1024);  // size 8MB
    for (size_t i = 0; i < big.size(); ++i) {
        big[i] = i % 251;
    }

    std::string ticket = store.put(big.data(), big.size());
    std::vector<uint8_t> result = store.take(ticket);

    assert(result == big);
}

// Test for handing over an owned vector (the JNI path) instead of a pointer
static void test_owned_vector_input(){
    xybrid::XybridByteStore store;

    std::vector<uint8_t> data = {7, 8, 9};
    std::string ticket = store.put(std::vector<uint8_t>(data));
    std::string empty_ticket = store.put(std::vector<uint8_t>());

    assert(ticket != empty_ticket);
    assert(store.take(ticket) == data);
    assert(store.take(empty_ticket).empty());
}

int main(){ 
    test_bytes_returned();
    test_empty_buffers();
    test_same_buffer_extract();
    test_discard_taken_ticket();
    test_discarded_ticket();
    test_ticket_uniqueness();
    test_view_data_input();
    test_large_buffers();
    test_owned_vector_input();
    
    return 0;
}
