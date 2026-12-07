from agent_gateway.tool_result_semantics import classify_semantic_tool_error


def test_classifies_status_error_payload() -> None:
  payload = {
    "status": "error",
    "error": {"code": "not_found", "message": "Ticker X not found"},
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error == {
    "code": "tool_status_error",
    "message": "Ticker X not found",
    "source": "status",
    "status": "error",
    "sub_code": "not_found",
  }


def test_does_not_classify_status_not_found_payload() -> None:
  payload = {
    "status": "not_found",
    "error_type": "artifact_not_found",
    "error": "Artifact not found",
  }

  assert classify_semantic_tool_error(payload) is None


def test_classifies_status_unavailable_typed_refusal_as_a_failure() -> None:
  payload = {
    "status": "unavailable",
    "error_type": "transaction_provider_unavailable",
    "message": "Provider is unavailable",
  }

  assert classify_semantic_tool_error(payload) == {
    "code": "tool_status_unavailable",
    "message": "Provider is unavailable",
    "source": "status",
    "status": "unavailable",
    "sub_code": "transaction_provider_unavailable",
  }


def test_status_unavailable_keeps_owner_retry_after_seconds() -> None:
  payload = {
    "status": "unavailable",
    "error_type": "transaction_provider_unavailable",
    "message": "503 Service Unavailable — provider cooldown",
    "retry_after_seconds": 367,
  }

  semantic = classify_semantic_tool_error(payload)

  assert semantic is not None
  assert semantic["retry_after_seconds"] == 367
  omitted = classify_semantic_tool_error({**payload, "retry_after_seconds": True})
  assert omitted is not None
  assert "retry_after_seconds" not in omitted


def test_status_unavailable_read_without_a_typed_refusal_is_an_answer() -> None:
  assert classify_semantic_tool_error({"status": "unavailable", "reason": "read_failed"}) is None


def test_classifies_status_error_payload_without_detail() -> None:
  payload = {
    "status": "error",
    "error": "",
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error == {
    "code": "tool_status_error",
    "message": "Tool result reported status=error without error detail",
    "source": "status",
    "status": "error",
    "sub_code": "empty_error_detail",
  }


def test_classifies_status_error_payload_with_empty_nested_error_and_top_level_message() -> None:
  payload = {
    "status": "error",
    "error": {},
    "message": "Artifact not found",
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error == {
    "code": "tool_status_error",
    "message": "Artifact not found",
    "source": "status",
    "status": "error",
  }


def test_classifies_status_error_payload_with_nested_validation_details() -> None:
  payload = {
    "status": "error",
    "error": {
      "validation_errors": [
        {"type": "missing", "loc": ["artifact_id"], "msg": "Field required"},
      ],
    },
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error == {
    "code": "tool_status_error",
    "message": "Tool result reported status=error; validation_errors: artifact_id: Field required",
    "source": "status",
    "status": "error",
  }


def test_classifies_success_false_payload() -> None:
  payload = {
    "success": False,
    "reason": "No rows matched",
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error == {
    "code": "tool_success_false",
    "message": "No rows matched",
    "source": "success",
    "success": False,
  }


def test_classifies_status_error_payload_with_validation_details() -> None:
  payload = {
    "status": "error",
    "error": "decisions-log entry is invalid",
    "error_code": "invalid_decisions_log_entry",
    "validation_error": True,
    "validation_errors": [
      {"type": "missing", "loc": ["date"], "msg": "Field required"},
      {
        "type": "dict_type",
        "loc": ["patch_ops_applied", 0],
        "msg": "Input should be a valid dictionary",
      },
    ],
    "required_fields": ["date", "skill", "decision", "rationale"],
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error is not None
  assert semantic_error["code"] == "tool_status_error"
  assert semantic_error["source"] == "status"
  assert semantic_error["status"] == "error"
  assert semantic_error["sub_code"] == "invalid_decisions_log_entry"
  assert "decisions-log entry is invalid" in semantic_error["message"]
  assert "date: Field required" in semantic_error["message"]
  assert "patch_ops_applied.0: Input should be a valid dictionary" in semantic_error["message"]
  assert "required_fields: date, skill, decision, rationale" in semantic_error["message"]


def test_classifies_status_error_payload_with_errors_alias() -> None:
  payload = {
    "status": "error",
    "error": "price target validation failed",
    "error_type": "price_target_validation_error",
    "errors": [
      {"type": "missing", "loc": ["as_of"], "msg": "Field required"},
      {
        "type": "extra_forbidden",
        "loc": ["ranges", "currency"],
        "msg": "Extra inputs are not permitted",
      },
      {
        "type": "missing",
        "loc": ["driver_sensitivities", 0, "driver_key"],
        "msg": "Field required",
      },
    ],
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error is not None
  assert semantic_error["code"] == "tool_status_error"
  assert semantic_error["source"] == "status"
  assert semantic_error["status"] == "error"
  assert semantic_error["sub_code"] == "price_target_validation_error"
  assert "price target validation failed" in semantic_error["message"]
  assert "as_of: Field required" in semantic_error["message"]
  assert "ranges.currency: Extra inputs are not permitted" in semantic_error["message"]
  assert "driver_sensitivities.0.driver_key: Field required" in semantic_error["message"]


def test_warning_only_payload_is_not_semantic_error() -> None:
  assert classify_semantic_tool_error({"status": "success", "warning": "partial data"}) is None
  assert classify_semantic_tool_error({"response": "", "warning": "timed out"}) is None
  assert classify_semantic_tool_error(["status", "error"]) is None


def test_status_error_carries_repair_fix_and_example_as_typed_data() -> None:
  payload = {
    "status": "error",
    "error": {
      "code": "tool_status_error",
      "message": "invalid model-writer judgment field: targets_by_scenario.bull.dcf.wacc",
      "recoverable": True,
      "data": {
        "field": "targets_by_scenario.bull.dcf.wacc",
        "got": {"2026": 0.105},
        "fix": "include numeric WACC/discount-rate used for the scenario DCF",
        "example": {"wacc_pct": 0.105},
      },
    },
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error is not None
  assert semantic_error["message"] == "invalid model-writer judgment field: targets_by_scenario.bull.dcf.wacc"
  assert semantic_error["data"] == payload["error"]["data"]


def test_status_error_without_repair_data_is_unchanged() -> None:
  payload = {
    "status": "error",
    "error": {"code": "not_found", "message": "Ticker X not found"},
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error is not None
  assert semantic_error["message"] == "Ticker X not found"


def test_status_error_carries_the_fms_envelope_data_beside_a_string_error() -> None:
  # Risk's research adapter returns an FMS refusal as `error: <string>` and the
  # typed envelope under `fms_error`; its data (reason, got, fix, next_call) is the
  # owner's repair facts and must ride the classified error, not be dropped.
  next_call = {"tool_name": "filings_read", "arguments": {"document_id": "edgar:1", "char_start": 0, "char_end": 20000}}
  fms_data = {
    "reason": "unverified_citation",
    "got": [{"alias": "src_1", "next_call": next_call}],
    "fix": "read a bounded window",
    "next_call": next_call,
  }
  payload = {
    "status": "error",
    "error": "unverified_citation: register_sources did not register src_1",
    "error_type": "fms_invalid_judgment",
    "validation_error": True,
    "fms_error": {"type": "INVALID_JUDGMENT", "message": "unverified_citation", "data": fms_data},
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error is not None
  assert semantic_error["sub_code"] == "fms_invalid_judgment"
  assert semantic_error["data"] == fms_data
  assert semantic_error["data"] is not fms_data


def test_status_error_without_owner_data_has_no_data_key() -> None:
  semantic_error = classify_semantic_tool_error({"status": "error", "error": {"code": "no_rows", "message": "No rows"}})

  assert semantic_error is not None
  assert "data" not in semantic_error



def test_status_error_surfaces_fms_validation_details_with_repair_hints() -> None:
  payload = {
    "status": "error",
    "error": {
      "type": "INVALID_JUDGMENT",
      "message": "patch ops failed schema validation",
      "recoverable": True,
      "data": {
        "got": [
          {
            "type": "value_error",
            "loc": [],
            "msg": (
              "Value error, op_ids must be unique within batch; "
              "duplicates: ['op_add_risk_x']"
            ),
          },
        ],
        "fix": "f",
        "example": {"a": 1},
      },
    },
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error is not None
  message = semantic_error["message"]
  assert "details=Value error, op_ids must be unique within batch" in message
  assert "duplicates: ['op_add_risk_x']" in message
  assert "fix=" not in message
  assert "example=" not in message
  assert semantic_error["data"]["fix"] == "f"
  assert semantic_error["data"]["example"] == {"a": 1}
  assert semantic_error["data"]["got"] == payload["error"]["data"]["got"]


def test_status_error_does_not_surface_string_data_got() -> None:
  payload = {
    "status": "error",
    "error": {
      "message": "filing lookup failed",
      "data": {"got": "0000320193-25-000079"},
    },
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error is not None
  assert semantic_error["message"] == "filing lookup failed"


def test_status_error_elides_more_than_five_data_got_details() -> None:
  payload = {
    "status": "error",
    "error": {
      "message": "patch ops failed schema validation",
      "data": {
        "got": [
          {"loc": ["ops", index], "msg": f"invalid operation {index}"}
          for index in range(6)
        ],
      },
    },
  }

  semantic_error = classify_semantic_tool_error(payload)

  assert semantic_error is not None
  message = semantic_error["message"]
  assert "details=ops.0: invalid operation 0" in message
  assert "ops.4: invalid operation 4" in message
  assert "ops.5: invalid operation 5" not in message
  assert "..." in message


def test_owner_type_is_lifted_without_replacing_existing_code_precedence() -> None:
  owner = {
    "type": "integrity_refusal",
    "message": "Portfolio not found",
    "next_call": ["hank", "tool", "list_portfolios"],
  }
  result = {"status": "error", "error": owner}
  semantic_error = classify_semantic_tool_error(result)
  assert semantic_error is not None
  assert semantic_error["sub_code"] == "integrity_refusal"
  for key in ("code", "sub_code", "error_code", "error_type"):
    nested_error = classify_semantic_tool_error({
      "status": "error", "error": {**owner, key: "existing"},
    })
    assert nested_error is not None
    assert nested_error["sub_code"] == "existing"
    top_level_error = classify_semantic_tool_error({
      "status": "error", "type": "integrity_refusal", key: "existing",
    })
    assert top_level_error is not None
    assert top_level_error["sub_code"] == "existing"
  decision_error = classify_semantic_tool_error({
    "status": "error", "type": "needs_decision",
  })
  assert decision_error is not None
  assert decision_error["sub_code"] == "needs_decision"


def test_status_error_preserves_boolean_retryable_flag() -> None:
  top_level = classify_semantic_tool_error({
    "status": "error",
    "error": {
      "code": "current_model_artifact_integrity_failed",
      "message": "Model artifact failed verification",
    },
    "retryable": False,
  })
  assert top_level is not None
  assert top_level["retryable"] is False

  nested = classify_semantic_tool_error({
    "status": "error",
    "error": {
      "code": "transient_rate_limit",
      "message": "Try again",
      "retryable": True,
    },
  })
  assert nested is not None
  assert nested["retryable"] is True

  non_bool = classify_semantic_tool_error({
    "status": "error",
    "error": {"code": "bad", "message": "oops"},
    "retryable": "false",
  })
  assert non_bool is not None
  assert "retryable" not in non_bool
