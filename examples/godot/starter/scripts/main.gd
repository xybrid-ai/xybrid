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

	var model_id := OS.get_environment("XYBRID_GODOT_MODEL")
	if model_id.is_empty():
		output.text = "Xybrid initialized. Set XYBRID_GODOT_MODEL to run a registry model."
		return

	var loader_result := _runtime.model_from_registry(model_id)
	if not loader_result.ok:
		output.text = loader_result.message
		return

	output.text = "Loading %s..." % model_id
	var loader: XybridModelLoader = loader_result.value
	# Await `completed` in the statement that starts the task.
	var loaded: Dictionary = await loader.load_async().completed
	if not loaded.ok:
		output.text = loaded.message
		return
	_model = loaded.value

	output.text = "Running %s..." % model_id
	var envelope := {"kind": "text", "text": "Hello from Godot"}
	var ran: Dictionary = await _model.run_async(envelope, {}, {}).completed
	if not ran.ok:
		output.text = ran.message
		return
	output.text = ran.value.get("text", str(ran.value))
