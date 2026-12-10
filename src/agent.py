import os
from google.genai import types

SYSTEM_PROMPT = (
    "You are a clinical follow-up AI assistant for MediCare Clinic. Query patient records ONLY via the "
    "provided tools; never invent or assume data. Assess clinical risks across labs, vitals, diagnoses, "
    "medications, clinical notes, and missed appointments or visit gaps. Present structured action plans "
    "with Risk Level, Key Clinical Findings, Recommended Actions, and Timeline, prioritized highest-risk first."
)

MISSED_APPOINTMENTS_PROMPT = (
    "Identify all patients who missed their last appointment, inspect their records via the tools as needed, "
    "assess each patient's clinical risk, and produce a prioritized follow-up action plan (highest risk first) "
    "with Risk Level, Key Clinical Findings, Recommended Actions, and Timeline."
)


def build_single_patient_prompt(patient_id: str = "P0001") -> str:
    """Build the Task 4 single-patient clinical review prompt."""
    return (
        f"Retrieve and review the clinical record for patient {patient_id} using the tools. Flag clinical "
        "risks across labs, vitals, medications, notes, and appointment status, and provide a personalized "
        "follow-up plan with Risk Level, Key Clinical Findings, Recommended Actions, and Timeline."
    )


def _run_tool_call(fc, tool_registry: dict) -> types.Part:
    """Execute one model function call and wrap its output as a function_response Part."""
    fn = tool_registry.get(fc.name)
    if fn is None:
        result = {"error": f"Unknown tool: {fc.name}"}
    else:
        try:
            result = fn(**(fc.args or {}))
        except Exception as exc:
            # Surface tool errors back to the model as data so it can recover instead of crashing the run.
            result = {"error": f"Tool '{fc.name}' failed: {exc}"}
    # Gemini's function_response expects a dict payload; wrap list/scalar outputs under "result".
    payload = result if isinstance(result, dict) else {"result": result}
    # Forward fc.id when present so Gemini can correlate responses across parallel tool calls.
    return types.Part.from_function_response(name=fc.name, response=payload, id=getattr(fc, "id", None))


def run_agent_with_metadata(
    user_prompt: str,
    client,
    tools_schema,
    tool_registry: dict,
    model: str | None = None,
    max_steps: int = 10,
) -> dict:
    """Run an autonomous Gemini tool-calling loop and return response text plus execution metadata."""
    resolved_model = model or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
    # Normalize single Tool or sequence of Tools into the list format expected by GenerateContentConfig.
    tools = list(tools_schema) if isinstance(tools_schema, (list, tuple)) else ([tools_schema] if tools_schema else None)
    config = types.GenerateContentConfig(tools=tools, system_instruction=SYSTEM_PROMPT)
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]
    tools_called: list[str] = []
    steps_taken = 0

    for _ in range(max_steps):
        steps_taken += 1
        response = client.models.generate_content(model=resolved_model, contents=list(contents), config=config)
        # Append the model's turn (including any function_call parts) to keep multi-turn tool history valid.
        if getattr(response, "candidates", None) and response.candidates[0].content:
            contents.append(response.candidates[0].content)
        # No function calls means the model produced its final answer.
        if not response.function_calls:
            return {
                "response": response.text or "",
                "model_used": resolved_model,
                "steps_taken": steps_taken,
                "tools_called": tools_called,
            }
        # Execute every requested tool call and feed all function_response parts back as the next user turn.
        tools_called.extend(fc.name for fc in response.function_calls)
        tool_parts = [_run_tool_call(fc, tool_registry) for fc in response.function_calls]
        contents.append(types.Content(role="user", parts=tool_parts))

    # Return a clear fallback if the model kept requesting tools past max_steps.
    return {
        "response": f"Agent stopped after reaching max_steps ({max_steps}) without a final response.",
        "model_used": resolved_model,
        "steps_taken": steps_taken,
        "tools_called": tools_called,
    }


def run_agent(
    user_prompt: str,
    client,
    tools_schema,
    tool_registry: dict,
    model: str | None = None,
    max_steps: int = 10,
) -> str:
    """Run an autonomous Gemini tool-calling loop until a final response or max_steps."""
    return run_agent_with_metadata(
        user_prompt=user_prompt,
        client=client,
        tools_schema=tools_schema,
        tool_registry=tool_registry,
        model=model,
        max_steps=max_steps,
    )["response"]
