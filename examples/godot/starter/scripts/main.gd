extends Control

@onready var output: Label = $Output

var _runtime := XybridRuntime.new()
# Kept in a member so the model outlives this function.
var _model: XybridModel


func _ready() -> void:
	var cache_dir := OS.get_user_data_dir().path_join("xybrid-cache")
	var init_result := _runtime.init("", "", cache_dir)
	if not init_result.ok:
		output.text = init_result.message
		return

	# A local model directory wins over a registry model ID: the developer
	# already has the model on disk, so nothing here may trigger a download.
	var model_dir := OS.get_environment("XYBRID_GODOT_MODEL_DIR").strip_edges()
	var model_id := OS.get_environment("XYBRID_GODOT_MODEL")

	var loader_result: Dictionary
	var model_name := ""
	if not model_dir.is_empty():
		loader_result = _runtime.model_from_directory(model_dir)
		model_name = model_dir
	elif not model_id.is_empty():
		loader_result = _runtime.model_from_registry(model_id)
		model_name = model_id
	else:
		output.text = "Xybrid initialized. Set XYBRID_GODOT_MODEL to run a registry model, or XYBRID_GODOT_MODEL_DIR to run a local one."
		return

	# A failure here is reported as-is. There is no fallback to a download:
	# the developer asked for a model that is already on disk.
	if not loader_result.ok:
		output.text = loader_result.message
		return

	output.text = "Loading %s..." % model_name
	var loader: XybridModelLoader = loader_result.value
	# Await `completed` in the statement that starts the task.
	var loaded: Dictionary = await loader.load_async().completed
	if not loaded.ok:
		output.text = loaded.message
		return
	_model = loaded.value

	output.text = "Running %s..." % model_name
	var envelope := {"kind": "text", "text": "Hello from Godot"}
	var ran: Dictionary = await _model.run_async(envelope, {}, {}).completed
	if not ran.ok:
		output.text = ran.message
		return
	output.text = ran.value.get("text", str(ran.value))
