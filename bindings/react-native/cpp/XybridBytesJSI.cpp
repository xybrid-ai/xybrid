#include <utility>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <memory>
#include <string>

#include "XybridBytesJSI.h"

namespace jsi = facebook::jsi;

namespace xybrid {

    namespace {

        class VectorBuffer : public jsi::MutableBuffer {
            public:
                explicit VectorBuffer(std::vector<uint8_t> bytes) : bytes_(std::move(bytes)) {}
                
                size_t size() const override {
                    return bytes_.size();
                }
                
                uint8_t *data() override {
                    return bytes_.data();
                }

            private:
                std::vector<uint8_t> bytes_;
        };

    } // namespace

    void installXybridBytes(jsi::Runtime& rt, std::shared_ptr<XybridByteStore> store) {
        store->clear();
        jsi::Object bytes(rt);   // an empty JS object: {}

        auto put = jsi::Function::createFromHostFunction(
            rt, jsi::PropNameID::forAscii(rt, "put"), 1,          // JS name "put", takes 1 argument
            [store](jsi::Runtime& rt, const jsi::Value& /*thisValue*/,
                const jsi::Value* args, size_t count) -> jsi::Value {
                if(count < 1){
                    throw jsi::JSError(rt, "Too few arguments");
                }
                jsi::Object view = args[0].asObject(rt);

                double offset = view.getProperty(rt, "byteOffset").asNumber();
                double length = view.getProperty(rt, "byteLength").asNumber();

                jsi::ArrayBuffer buffer = view.getProperty(rt, "buffer").asObject(rt).getArrayBuffer(rt);

                if (!(offset >= 0) || !(length >= 0) || offset + length > buffer.size(rt)){
                    throw jsi::JSError(rt, "Wrong Offset or Length inputs or out of bounds input");
                }
                
                size_t byteOffset = static_cast<size_t>(offset);
                size_t byteLength = static_cast<size_t>(length);

                auto pointer = buffer.data(rt) + byteOffset;

                std::string ticket = store->put(pointer, byteLength);

                return jsi::String::createFromUtf8(rt, ticket);
                }
        );

        auto take = jsi::Function::createFromHostFunction(
            rt, jsi::PropNameID::forAscii(rt, "take"), 1,
            [store](jsi::Runtime &rt, const jsi::Value &/*thisValue*/,
                const jsi::Value *args, size_t count) -> jsi::Value {
                    if(count < 1){
                        throw jsi::JSError(rt, "Too few arguments");
                    }
                    std::string ticket = args[0].asString(rt).utf8(rt);

                    std::vector<uint8_t> vec;
                    try{
                        vec = store->take(ticket);
                    } catch(const std::out_of_range&) {
                        throw jsi::JSError(rt, "xybrid_handle: unknown or already-taken ticket " + ticket);
                    }

                    jsi::ArrayBuffer arrayBuffer(rt, std::make_shared<VectorBuffer>(std::move(vec)));

                    return rt.global().getPropertyAsFunction(rt, "Uint8Array").callAsConstructor(rt, arrayBuffer);
                }
        );

        auto discard = jsi::Function::createFromHostFunction(
            rt, jsi::PropNameID::forAscii(rt, "discard"), 1,
            [store](jsi::Runtime &rt, const jsi::Value &/*thisValue*/,
                const jsi::Value *args, size_t count) -> jsi::Value {
                    if(count < 1){
                        throw jsi::JSError(rt, "Too few arguments");
                    }
                    std::string ticket = args[0].asString(rt).utf8(rt);

                    store->discard(ticket);

                    return jsi::Value::undefined();
                }
        );

        bytes.setProperty(rt, "put", put);
        bytes.setProperty(rt, "take", take);
        bytes.setProperty(rt, "discard", discard);

        rt.global().setProperty(rt, "__xybridBytes", bytes);      // global.__xybridBytes = bytes

    }

} // namespace xybrid
