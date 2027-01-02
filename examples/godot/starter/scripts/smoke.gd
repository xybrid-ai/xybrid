extends SceneTree

# Headless check of the extension, run by tools/scripts/godot-smoke.sh.
#
# The script stages a model directory with valid metadata and no weights, so
# the async chain (load_async, then run_async if the load succeeds) must end
# with ok == false. A second model exercises ONNX Runtime with real weights.
# Every task must emit `completed` exactly once.
#
# Bad input is checked too: the binding refuses a blank model ID and two
# unusable envelopes while it reads GDScript input. Those calls are
# synchronous and return before the async chain starts, so they are checked
# before any task is started.

var _started := 0
var _completions := 0


func _initialize() -> void:
	create_timer(15.0).timeout.connect(func() -> void: _fail("timed out waiting for completed"))
	var runtime := XybridRuntime.new()
	var init_result := runtime.init("", "", OS.get_user_data_dir().path_join("xybrid-cache"))
	if not init_result.ok:
		_fail("init: %s" % init_result.message)
		return

	if not _check_invalid_input(runtime):
		return

	var model_dir := OS.get_environment("XYBRID_GODOT_SMOKE_MODEL_DIR")
	if model_dir.is_empty():
		_fail("XYBRID_GODOT_SMOKE_MODEL_DIR is not set")
		return
	var loader_result := runtime.model_from_directory(model_dir)
	if not loader_result.ok:
		_fail("model_from_directory: %s" % loader_result.message)
		return

	var loader: XybridModelLoader = loader_result.value
	var result := await _complete(loader.load_async())
	if result.ok:
		var model: XybridModel = result.value
		result = await _complete(model.run_async({"kind": "text", "text": "smoke"}, {}, {}))
	if result.ok:
		_fail("the async chain succeeded without model weights")
		return
	if result.code == 0 or not "model.onnx" in result.message:
		_fail("expected missing model weights, got %s" % result.message)
		return
	print("xybrid godot smoke: async chain ended with code %d: %s" % [result.code, result.message])

	# Missing weights fail before ORT loads. Run a tiny offline graph too so a
	# missing or undiscoverable shared library cannot pass the smoke test.
	var tts_dir := OS.get_environment("XYBRID_GODOT_SMOKE_TTS_DIR")
	var tts_loader := runtime.model_from_directory(tts_dir)
	if not tts_loader.ok:
		_fail("TTS fixture: %s" % tts_loader.message)
		return
	var loaded := await _complete(tts_loader.value.load_async())
	if not loaded.ok:
		_fail("TTS load: %s" % loaded.message)
		return
	var tts: XybridModel = loaded.value
	var audio := await _complete(tts.run_async({"kind": "text", "text": "Hello"}, {}, {}))
	if not audio.ok:
		_fail("TTS inference: %s" % audio.message)
		return
	if audio.value.audio_bytes.is_empty() or int(audio.value.metadata.sample_rate) != 24000:
		_fail("expected nonempty 24 kHz audio")
		return

	# A second emission would arrive on a later frame.
	for i in 3:
		await process_frame
	if _completions != _started:
		_fail("%d tasks emitted completed %d times" % [_started, _completions])
		return

	print("xybrid godot smoke ok")
	quit(0)


# Bad input the binding refuses before it reaches a backend. Each case is
# synchronous and returns the documented failure dictionary: ok == false,
# code == 0, retryable == false and a nonempty message. The text of the
# message is not matched, only that it says something.
#
# The third case replaces the out-of-range byte of issue #917. Godot converts
# an Array to a PackedByteArray before the binding reads it, and that
# conversion wraps out-of-range values instead of rejecting them:
# PackedByteArray([256]) is [0] and PackedByteArray([-1]) is [255]. The
# binding therefore never sees a byte outside 0..=255, so an envelope with
# bytes [256] is accepted. A multipart part that is not a Dictionary is the
# closest reachable mistake of the same shape.
func _check_invalid_input(runtime: XybridRuntime) -> bool:
	var context := XybridConversationContext.new()

	if not _check_failure("model_from_registry with a blank model ID",
			runtime.model_from_registry("   ")):
		return false
	if not _check_failure("context.push with an unsupported envelope kind",
			context.push({"kind": "unknown"})):
		return false
	if not _check_failure("context.push with a multipart part that is not a Dictionary",
			context.push({"kind": "multipart", "parts": [1]})):
		return false

	# A refused envelope must not break the context: the binding reads the
	# envelope before it stores it, so a valid envelope after a refused one is
	# still accepted.
	if not context.push({"kind": "text", "role": "user", "text": "after a refused push"}).ok:
		_fail("the context did not accept a valid envelope after a refused one")
		return false
	return true


# Assert one failure dictionary: ok == false, code == 0, retryable == false and
# a nonempty message. The async counters are left alone: these calls are
# synchronous and start no task, and the script checks the counters once the
# async chain has run.
func _check_failure(case: String, result: Dictionary) -> bool:
	if result.ok:
		_fail("%s: expected a failure, got ok" % case)
		return false
	if int(result.code) != 0:
		_fail("%s: expected code 0, got %d" % [case, int(result.code)])
		return false
	if bool(result.retryable):
		_fail("%s: expected retryable false" % case)
		return false
	if String(result.message).is_empty():
		_fail("%s: expected a nonempty message" % case)
		return false
	return true


func _complete(task: XybridTask) -> Dictionary:
	_started += 1
	task.completed.connect(func(_result: Dictionary) -> void: _completions += 1)
	var result: Dictionary = await task.completed
	if not task.is_done() or task.result() != result:
		_fail("is_done() and result() disagree with completed")
	return result


func _fail(message: String) -> void:
	push_error("xybrid godot smoke failed: %s" % message)
	quit(1)
