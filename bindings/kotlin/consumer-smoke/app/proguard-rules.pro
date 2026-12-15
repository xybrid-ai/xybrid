# The release build is minified only to check the AAR's own keep rules
# (bindings/kotlin/consumer-rules.pro, shipped as proguard.txt). Keep the app's
# entry point and nothing of the SDK: what R8 keeps of ai.xybrid must come from
# the AAR, as it would in a real app.
-keep class ai.xybrid.smoke.Smoke { *; }
