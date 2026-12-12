extends SceneTree

# Headless check of the extension, run by tools/scripts/godot-smoke.sh.
#
# The script stages a model directory with valid metadata and no weights, so
# the async chain (load_async, then run_async if the load succeeds) must end
# with ok == false. A second model exercises ONNX Runtime with real weights.
# Every task must emit `completed` exactly once.

var _started := 0
var _completions := 0


func _initialize() -> void:
	create_timer(15.0).timeout.connect(func() -> void: _fail("timed out waiting for completed"))
	var runtime := XybridRuntime.new()
	var init_result := runtime.init("", "", OS.get_user_data_dir().path_join("xybrid-cache"))
	if not init_result.ok:
		_fail("init: %s" % init_result.message)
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
