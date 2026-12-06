from pathlib import Path
from unittest.mock import MagicMock

from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _text_response(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=text)],
                )
            )
        ]
    )


def _tool_call_response(
    calls: list[tuple[str, dict | None]],
) -> types.GenerateContentResponse:
    parts = [
        types.Part(function_call=types.FunctionCall(name=name, args=args))
        for name, args in calls
    ]
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts)
            )
        ]
    )


def _dummy_tool_schema() -> types.Tool:
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_patient_record",
                description="Fetch patient record by ID.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={"patient_id": types.Schema(type=types.Type.STRING)},
                    required=["patient_id"],
                ),
            )
        ]
    )


def test_agent_direct_response_no_tools(monkeypatch) -> None:
    from src.agent import SYSTEM_PROMPT, run_agent

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    client = MagicMock()
    client.models.generate_content.return_value = _text_response("Direct clinical summary.")

    result = run_agent(
        user_prompt="Summarize general follow-up workflow.",
        client=client,
        tools_schema=_dummy_tool_schema(),
        tool_registry={},
    )

    assert result == "Direct clinical summary."
    assert client.models.generate_content.call_count == 1
    call_kwargs = client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert isinstance(call_kwargs["config"], types.GenerateContentConfig)
    assert call_kwargs["config"].system_instruction == SYSTEM_PROMPT
    assert len(call_kwargs["config"].tools) == 1
    for term in ("tool", "Risk Level", "Key Clinical Findings", "Recommended Actions", "Timeline"):
        assert term.lower() in SYSTEM_PROMPT.lower()


def test_agent_single_tool_call(monkeypatch) -> None:
    from src.agent import run_agent

    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
    mock_tool = MagicMock(return_value={"patient_id": "P0001", "lab_value": 9.9})
    client = MagicMock()
    client.models.generate_content.side_effect = [
        _tool_call_response([("get_patient_record", {"patient_id": "P0001"})]),
        _text_response("Risk Level: High\nKey Clinical Findings: HbA1c 9.9%"),
    ]

    result = run_agent(
        user_prompt="Analyze patient P0001.",
        client=client,
        tools_schema=[_dummy_tool_schema()],
        tool_registry={"get_patient_record": mock_tool},
    )

    assert "Risk Level: High" in result
    mock_tool.assert_called_once_with(patient_id="P0001")
    assert client.models.generate_content.call_count == 2

    second_call_kwargs = client.models.generate_content.call_args_list[1].kwargs
    assert second_call_kwargs["model"] == "gemini-4-hydrogen"
    history = second_call_kwargs["contents"]
    assert len(history) == 3
    assert history[0].role == "user"
    assert history[1].role == "model"
    assert history[2].role == "user"
    fn_resp = history[2].parts[0].function_response
    assert fn_resp.name == "get_patient_record"
    assert fn_resp.response == {"patient_id": "P0001", "lab_value": 9.9}


def test_agent_multi_step_tool_calls() -> None:
    from src.agent import run_agent

    missed_fn = MagicMock(return_value=[{"patient_id": "P0018", "missed_last_appointment": "Yes"}])
    record_fn = MagicMock(return_value={"patient_id": "P0018", "diagnosis": "Heart Failure", "lab_value": 952.3})
    client = MagicMock()
    client.models.generate_content.side_effect = [
        _tool_call_response([("get_missed_appointment_patients", None)]),
        _tool_call_response([("get_patient_record", {"patient_id": "P0018"})]),
        _text_response("Prioritized plan for P0018."),
    ]

    result = run_agent(
        user_prompt="Review missed appointments.",
        client=client,
        tools_schema=_dummy_tool_schema(),
        tool_registry={
            "get_missed_appointment_patients": missed_fn,
            "get_patient_record": record_fn,
        },
        model="gemini-3.8-flash",
    )

    assert result == "Prioritized plan for P0018."
    missed_fn.assert_called_once_with()
    record_fn.assert_called_once_with(patient_id="P0018")
    assert client.models.generate_content.call_count == 3

    turn2_history = client.models.generate_content.call_args_list[1].kwargs["contents"]
    assert turn2_history[-1].parts[0].function_response.response == {
        "result": [{"patient_id": "P0018", "missed_last_appointment": "Yes"}]
    }


def test_agent_unknown_tool_handling() -> None:
    from src.agent import run_agent

    def broken_tool(**_kwargs):
        raise RuntimeError("tool backend unavailable")

    client = MagicMock()
    client.models.generate_content.side_effect = [
        _tool_call_response([("nonexistent_tool", {"foo": "bar"}), ("broken_tool", {})]),
        _text_response("Recovered cleanly after tool errors."),
    ]

    result = run_agent(
        user_prompt="Try unavailable tools.",
        client=client,
        tools_schema=_dummy_tool_schema(),
        tool_registry={"broken_tool": broken_tool},
    )

    assert result == "Recovered cleanly after tool errors."
    turn2_history = client.models.generate_content.call_args_list[1].kwargs["contents"]
    resp_parts = turn2_history[-1].parts
    assert len(resp_parts) == 2
    assert "error" in resp_parts[0].function_response.response
    assert "nonexistent_tool" in resp_parts[0].function_response.response["error"]
    assert "error" in resp_parts[1].function_response.response
    assert "tool backend unavailable" in resp_parts[1].function_response.response["error"]


def test_agent_max_iterations_guard() -> None:
    from src.agent import run_agent

    ping_tool = MagicMock(return_value={"status": "pending"})
    client = MagicMock()
    client.models.generate_content.return_value = _tool_call_response([("ping", {})])

    result = run_agent(
        user_prompt="Loop indefinitely.",
        client=client,
        tools_schema=_dummy_tool_schema(),
        tool_registry={"ping": ping_tool},
        max_steps=3,
    )

    assert client.models.generate_content.call_count == 3
    assert ping_tool.call_count == 3
    assert "max" in result.lower() or "3" in result


def test_task4_single_patient_workflow() -> None:
    from src.agent import build_single_patient_prompt, run_agent
    from src.data_loader import load_data
    from src.tools import TOOLS_SCHEMA, build_tool_registry

    df = load_data(str(PROJECT_ROOT / "patient_data.csv"))
    tool_registry = build_tool_registry(df)
    prompt = build_single_patient_prompt("P0001")
    assert "P0001" in prompt
    assert build_single_patient_prompt() == prompt

    observed_records: list[dict] = []

    def fake_generate_content(*, model, contents, config):
        if len(contents) == 1:
            return _tool_call_response([("get_patient_record", {"patient_id": "P0001"})])
        record = contents[-1].parts[0].function_response.response
        observed_records.append(record)
        return _text_response(
            f"Risk Level: High\n"
            f"Key Clinical Findings: {record['patient_name']} ({record['patient_id']}) "
            f"has {record['diagnosis']} with {record['lab_test']} {record['lab_value']}{record['lab_unit']} "
            f"and BP {record['vitals_bp_systolic']}/{record['vitals_bp_diastolic']} mmHg.\n"
            f"Recommended Actions: Schedule urgent glycemic and blood pressure review.\n"
            f"Timeline: Within 48 hours."
        )

    client = MagicMock()
    client.models.generate_content.side_effect = fake_generate_content

    result = run_agent(
        user_prompt=prompt,
        client=client,
        tools_schema=TOOLS_SCHEMA,
        tool_registry=tool_registry,
    )

    assert len(observed_records) == 1
    assert observed_records[0]["patient_id"] == "P0001"
    assert observed_records[0]["patient_name"] == "Aarav Sharma"
    assert observed_records[0]["lab_value"] == 9.9
    for section in ("Risk Level", "Key Clinical Findings", "Recommended Actions", "Timeline"):
        assert section in result
    assert "Aarav Sharma" in result


def test_task5_missed_appointment_workflow() -> None:
    from src.agent import MISSED_APPOINTMENTS_PROMPT, run_agent
    from src.data_loader import load_data
    from src.tools import TOOLS_SCHEMA, build_tool_registry

    df = load_data(str(PROJECT_ROOT / "patient_data.csv"))
    tool_registry = build_tool_registry(df)
    observed_missed: list[list[dict]] = []

    def fake_generate_content(*, model, contents, config):
        if len(contents) == 1:
            return _tool_call_response(
                [("get_missed_appointment_patients", {"sort_by": "days_since_last_visit", "descending": True})]
            )
        if len(contents) == 3:
            missed_payload = contents[-1].parts[0].function_response.response
            patients = missed_payload["result"]
            observed_missed.append(patients)
            top_id = patients[0]["patient_id"]
            return _tool_call_response([("get_patient_record", {"patient_id": top_id})])

        top_record = contents[-1].parts[0].function_response.response
        return _text_response(
            f"Prioritized Care Coordination Plan ({len(observed_missed[0])} missed-visit patients):\n"
            f"1. {top_record['patient_id']} ({top_record['patient_name']}) - "
            f"Risk Level: High | Key Clinical Findings: {top_record['diagnosis']}, "
            f"{top_record['lab_test']} {top_record['lab_value']}{top_record['lab_unit']}, "
            f"{top_record['days_since_last_visit']} days overdue | "
            f"Recommended Actions: Immediate phone outreach and clinic reschedule | "
            f"Timeline: Within 24-48 hours."
        )

    client = MagicMock()
    client.models.generate_content.side_effect = fake_generate_content

    result = run_agent(
        user_prompt=MISSED_APPOINTMENTS_PROMPT,
        client=client,
        tools_schema=TOOLS_SCHEMA,
        tool_registry=tool_registry,
    )

    assert len(observed_missed) == 1
    assert len(observed_missed[0]) == 15
    assert all(p["missed_last_appointment"] == "Yes" for p in observed_missed[0])
    assert observed_missed[0][0]["patient_id"] == "P0099"
    assert "P0099" in result
    assert "Risk Level" in result
    assert "Timeline" in result
