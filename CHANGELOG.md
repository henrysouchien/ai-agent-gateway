# Changelog

## Unreleased

- `run_agent`'s definition now carries what the profile prompts used to say about it: the child gets its own admitted tool grant and does not inherit the parent's tools, consecutive calls in one response run in parallel, a listed operation that matches the task runs its declared methodology and contract, and omitting `operation` selects explore for ad-hoc data gathering or a focused task no listed operation matches; `objective` asks for one specific task. `get_background_result` says a finished child's result is its final report with artifact and content references, not its transcript.

- `archive_session` takes `session_log_streams`: active log files the caller has read and found to hold the session's rows. A v2 stream is named for its workload and not its sessions, so the archive's file-name search finds none of an autonomous run's log; a caller that resolved the log by its rows can now have it copied, with its segments, prompts and spills.

- The model reads what a refusal means in the refusal itself: `tool_excluded` and `role_policy_denied` say the call did not run and that calling it again returns the same result, `unknown_tool` says no tool by that name exists and the names that run are the ones in the tool list, and a sub-agent's route-fault `operation_unavailable` names the operation that did not start. A refused approval (`user_denied`) says who refused it: "The user declined this call" with their reason, "The approval policy denied this call" for a policy auto-deny, or that the request expired; it used to say "Tool call denied by user" in all three. Codes are unchanged.

- `code_execute`'s description says the kernel's environment carries no gateway credentials in place of "do not copy secrets into Python", and a `tool_schema_unavailable` refusal no longer carries a `fix` telling the model to retry after the catalog is available, a step it cannot take.

- BREAKING: Wording no longer switches off a turn's visible text. A system prompt or message saying "tool-call messages are tool-only", "... must contain zero visible text" or "tool-only" with "text=0" used to delete the model's text from every tool-calling turn (journaled rules `system_prompt_tool_only` / `message_tool_only`); that text now stays. Only a caller's declared `text_transform` holds a turn's text back.

- The stub that stands for an aged tool result says `tool_result_read(spill_ref)` reads it back one bounded page per call (continue from `next_offset`) or searches it with `query`; it said the read "returns it in full", and a read returns at most a 40,000-character page.

- A truncated tool result no longer says "The full tool result was retained in the gateway event log": the event log keeps the same preview and the model cannot read it. It names `tool_result_read(spill_ref)` only when a readable spill was published for that result (not for errors, a failed spill or a sink without a reader).

- The compaction instruction no longer tells the summarizer its `<summary>` is the only text left in context: it replaces the conversation being compacted, and the system prompt and any newer messages (the portable path's verbatim tail and continuation) stay.

- A run that reaches its dollar spend ceiling is told so on its final turn, with the dollars spent and the ceiling, in place of "The turn budget for this request is spent"; its `soft_budget_final` event and returned action carry `kind="spend_usd"`, not `"turns"`. When it fires and what follows are unchanged.

- The todo checklist's turn scan takes a journal `user_message`'s recorded `origin` to tell the analyst's request from a runner nudge, matching the nudge wording only for rows without one: a request that began "You stopped with " was skipped as a nudge, and a runner row in unrecognised wording could become the root deliverable.

- A `get_agent_result_content` page that would stop within 12,000 wire characters of the end carries the rest (`AGENT_RESULT_CONTENT_TAIL_MAX_WIRE_CHARS`), so a page is 24,000 to 36,000 wire characters and no page leaves a short tail. Child reports run 20-35k characters; in three of seven live reads the first page was taken for the whole report, once with `remaining_chars` stated on it.

- A failure the owner types as a policy or input refusal is settled before its message is read for status codes, and a refusal typed in `sub_code` (`tool_status_error` / `invalid_input`) counts as one. A corpus read past the end of a transcript says "document offsets run 517-59298"; the 517 matched the 5xx pattern and the dispatcher retried the refusal four times, 28 seconds in one live run. A typed rate limit still outranks a typed refusal; rate-limit and transport wording in the message is consulted only when no typed refusal is present.

- The `code_execute` description no longer ends "Direct MCP tools remain useful for simple lookups."; its own second paragraph already says single reads belong on the direct tool surface.

- BREAKING: a settled child's result as the parent's model reads it (a `get_background_result` reply, a completion notice) carries `observed_source_count` in place of `evidence.observed_sources` / `child_evidence.observed_sources` (`runner_background_tasks.without_observed_sources`). The records are provenance with no index a parent can cite, and the foreground return already kept them from the model; a 29,014-character poll reply held 27,695 characters of them and put the content handle on its second page. The durable `TaskResult` and `agent_completion` envelope are unchanged.

- A `get_agent_result_content` page states `remaining_chars`: in a live run two reports with `end: false` were taken as read with a quarter of each unread.

- A `get_agent_result_content` page names the task whose result it is (`task_id`). The notice that carries a content handle is shown on one request; in a live run a parent that looked back for where its handle came from found only its own call and called the id "invented".

- BREAKING: a paged `get_background_result` reply states the task's own `status` on every page, as an unpaged reply does, and marks paging with `paged: true` and `last_page`. It used to say `status: "result_page"` with `complete: false`, which a parent read as a task still running and left a delivered result unread. Nothing but the model reads these fields.

- A queued child notification rides the request tail with the other per-request reminders, not the system prompt. The system prompt carries only the standing child-result trust policy (`build_child_trust_policy`), the same bytes on every request, so a notice no longer makes the provider read the whole history uncached (measured in a three-child run: three notices cost 1.08M of the parent's 1.58M fresh input tokens). `build_notification_reminder` returns the queued notifications alone, and `""` when none is queued; `TurnReminderState.notification_reminder` is split into `trust_policy` and `notifications`; `background_notifications_rendered` records `rendered_chars`. The delivery turn's user message says the notifications are included below.

- A placement's money confirmation carries Risk's `route_sentence` on each preview (`_PLACEMENT_FIELDS`), as served: the sentence saying where an order that does not go through SnapTrade is sent (Interactive Brokers, Charles Schwab, or a practice order's own practice sentence), null for a SnapTrade order. A Risk that does not serve the key raises the ask as before; nothing is refused for its absence. The CLI, the terminal client and the pane draw it beneath each order's heading, and a card that already draws a practice order's sentence does not draw it twice (`tests/fixtures/approval_confirmation/route_cases.json`).

- Money confirmation: Risk's `masked_reference` (the account as a card prints it, on `get_trade_confirmation` and `compose_cancel_confirmation`) is read and recorded on each placement preview and on a cancel. Present, it is a string in Risk's mask (four stars, or four stars and four upper-case letters or digits); in any other form the read is refused with `confirmation_incomplete` (`data.statement` is `masked_reference`), so an account number never reaches a card under that name. Absent is accepted for the pairing window only: when `config/sibling_floors.json` holds `risk_module` at the Risk revision that serves the key, absent refuses the read too. On one answer a `paper_order.account` that differs from `masked_reference` refuses the read (`the portfolio service named two different accounts for one instruction`). `account_id` stays in a cancel's record as the machines' fact; the CLI card (`agent_gateway_cli.approval_confirmation`) prints the account's name and masked reference and never `account_id`, and names no account when Risk states neither.

- Paper approval: the witness start fact lives in `agent_gateway.witness_instance` (`WitnessKind`, `WITNESS_KINDS`, `witness_kind`, `WitnessInstance`, `MASKED_ACCOUNT`, `masked_account`), a module that imports nothing of the gateway; `money_confirmation` imports from it and no longer defines them. The approval store, the approval remote and the money policy import the type from there, so importing a session or the CLI no longer loads the model authority through the decider's redaction chain (a strict operator route refused every local run). An account's mask has one form, four stars and four upper-case letters or digits (`****4567`), for Risk's `paper_order.account` and for a paper keeper's one account alike. The bare `****` Risk's mask gives a reference of four characters or fewer names no account: as `paper_order.account` it refuses the read, and no keeper is started with it. `witness_instance.masked_account(reference)` masks an account number by Risk's rule for the isolated launcher, which tells the router only the mask. `read_at` differs at every read, so nothing compares or hashes a `paper_order` whole: the decision reads its presence and `account`, and the argument hash, the trade record and the executable binding hold none of it.

- BREAKING: a development sign-in may approve an order for a proven paper account on a paper instance (`PAPER-ACCOUNT-TESTS-RUN-UNATTENDED-2026-11-18`), and what a development witness may approve is one value, `money_confirmation.WitnessKind` (`"practice"` or `"paper"`), never two booleans. `signed_in_person_may_decide` and `require_signed_in_person_for_order` take `witness_order` (computed only by `money_confirmation.witness_order_on_its_instance(request, witness_instance)`) and `witness_instance` (the keeper's kind); `practice_order_on_practice_instance`, `recorded_practice_order` and `decided_by_practice_witness` are replaced by `witness_order_on_its_instance`, `recorded_witness_order` and `decided_by_witness`. The money confirmation read records `paper: true` only when every instruction was served by Risk with `paper_order`: exactly the keys of `money_confirmation.PAPER_ORDER_KEYS` (`sentence`, `account`, `port_class`, `route`, `read_at`), each a non-blank string, `account` masked, `port_class` `paper`, `route` `direct`, `read_at` a UTC instant that is shown and never checked. A `paper_order` present in any other form, or together with `practice_order` on one answer or across one call's instructions, refuses the read with `confirmation_incomplete` (`data.statement` is `paper_order`), so no ask is raised. The keeper's start fact is `money_confirmation.WitnessInstance` (`kind`, and for a paper instance `paper_account`, its one account masked): the approval store's `practice_instance()` (a bool) is replaced by `witness_instance()` (a `WitnessInstance` or `None`) and the remote operation `instance.practice_broker` by `instance.witness_broker`, whose result is null or `{"kind", "paper_account"}`. A paper approval needs every instruction's `paper_order.account` to equal the keeper's `paper_account`. A keeper that predates the operation is no witness instance, and a keeper that cannot be read raises, so a decision that turns on the fact is answered 503 `approval_ledger_unavailable` (`approvals.keeper_witness_instance`) instead of being refused or passed. At a paper instance a session that states no sign-in method approves no money-class call and records no trade decision. The vote's reason for a paper approval begins with `PAPER_WITNESS_DECISION` and the keeper's order read states it. `RuntimeApprovalService` takes `witness_instance` in place of `practice_instance`; the router adds `--risk-paper-broker` with `--risk-paper-account` (refused with `--risk-practice-broker` and outside the isolated shape, as that flag is; `user_runtime_router.practice_broker_refusal` is `witness_broker_refusal(flag=...)`). Nothing is added to approval storage. Deploy the router and its placed runtimes at one revision: across the rename each side reads the other as no witness instance.

- Autonomous runs: a stored run's owner has one parse (`stored_run_owner`); an `owner_user_id` that is absent, null, blank, whitespace-padded or not text is refused by run and field, the run is declined and owned by nobody, and `user_id` never stands in for it (rehydrate, declined-row owner, host census). `run_owner_user_id` is removed.

- Credentials: a person's credential scope is parsed once (`normalize_user_scope`): absent is the organisation scope, a positive integer or its plain decimal text is a person, and anything else raises `UserScopeError` instead of becoming the organisation scope; a name is never a scope. A gateway roster role is exactly `owner` or `invite` (`parse_user_runtime_role`): a padded, cased or unknown role refuses the roster at import. The `agent` CLI's OAuth and pool `auth` verbs refuse a non-numeric `--user` (exit 2) and report a corrupt credential store by path (exit 1).

- An autonomous run's writer `attach` names its control run (`control_run_id`), and `SessionContextBuilder(run_chain=…)` replays only the segments of the runs in a resume chain (`rows_outside_run_chain`): a vote's or an input answer's successor is asked with its own run's turns, never another run's on the stream its owner's runs share. A successor whose approved call is not in its chain's rows ends `not_restorable`. An approval parked before this change names no run, so its successor ends `not_restorable`: deploy with no approval pending.

- A `model_fallback` exhausted notice carries the turn's failure text as plain text, so an autonomous child whose provider fails ends its turn on the `error` event instead of dying on the event channel's exact-JSON check.

- An autonomous child's live event stream that fills (event count or aggregate bytes) no longer fails the run: ordinary events stop two frames short of the bounds, the first refused one sends one typed `event_channel_overflow_finding` (`EventChannelOverflowFinding`: bound, limit, event_count, event_bytes; the parent validates it strictly), later ones are refused with `AutonomousEventChannelOverflowError` without closing the channel, and the terminal is still delivered and acknowledged.

- A stop-time checklist reminder after the stop that carried the answer comes after the final answer check and asks only for the checklist update; a reply of `todo` calls alone that leaves nothing open ends the run with no further model turn, so nothing follows the answer. A stop with no answer is reminded and continued as before.

- Approval continuation of a parked pipeline stage resolves its logical task through the shared `_logical_invocation_owner` (delegation or stage id) and its research binding, refusing a foreign stage ref (`logical_task_mismatch`) or tenant (`tenant_mismatch`), instead of ending `not_restorable`.

- BREAKING: `resolve_display` takes a fourth argument, `section_headers`: a tool's name to the heading its producer declares for each section key. MCP servers declare it as `meta["hank/section-headers"]`; the listing reads it once into `tool_metadata` (a malformed declaration is dropped with a warning) and `McpClientManager.get_tool_section_headers()` returns it. It is never put on a tool definition. `AgentSDKRunner` takes `get_tool_section_headers`.

- Portable compaction: a summariser's reasoning is never the summary (only its written `<summary>` block, from the last opener, counts); the request after a compaction always carries the continue-the-task nudge after the summary; a reply that is a `<summary>` document right after a compaction ends the turn with a plain `compaction_summary_answer` error instead of becoming the answer.

- Completion WAL: a workspace whose identity changed is refused before anything is applied and keeps its intent instead of becoming a permanent ambiguous block; an ambiguous record refuses later runs with a typed `SkillCompletionWalBlocked` naming its skill run and reason.

- Autonomous claim broker: a placed runtime asked to sign for someone it was not placed for rejects with `claim_subject_not_delegated` instead of `broker_failure`.

- Skill admission: settlement's fence check reads the session log under the lock its rotating appends hold, so a check that lands mid-rotation waits for it instead of failing a finished run.

- A tool card's detail line for a fiscal-year metric call (`full_year_mode` or `date_type: "FY"`) reads `FY 2025`; `Q4 2025` only when a quarter was asked.

- A stop during a tool call is recorded as the caller's stop, and a call that returned before a stop is recorded completed on both logs (R10-02 run 3, `docs/qa/journey-r10-02-run-3-2026-11-18.md` faults 1, 2 and 4). A stopped run (`request_stop`) whose cancellation carries no cause (an MCP call or local handler ending on the tool abort event raises a bare `CancelledError()` before the task's own cancel lands) now records `run_error` and `interrupted` as `caller_aborted`, so the turn replays as closed instead of as a `graceful_shutdown` interruption. After a call's dispatch returns, its boundary projection, compaction, spill set, event sanitizing and stream projection run on a worker thread (`asyncio.to_thread`), so a large result or a stalled spill write no longer holds the event loop and a `POST /chat/cancel` is read at once; a cancel that arrives while the returned call is being recorded is held until its `tool_call_complete` is on the session log and the turn's event log, then ends the run. A held stop is never lost: when recording the call then fails, the stop is raised from that failure, so the run still ends `caller_aborted` and its `run_error` record names the failure as the cause. `tool_call_start` (and a cancelled call's `tool_call_complete`) likewise reach both logs or neither. Each `tool_call_interrupted` the run's closure writes for a started call with no completion is now also appended to the turn's event log, ahead of `interrupted`. A reader of the turn's event log may conclude, once it holds `interrupted`, that a started call with no completion never returned; before that, a missing completion means nothing.

- A rendered bounded financial read whose `tool_call_complete` event outgrows the 2 MiB event frame is recorded on the session log instead of failing the call, and streamed where the channel's frame admits it (the autonomous event channel refuses the over-frame event and records a frame-cap finding). `project_tool_call_complete_for_stream` now asks whether compaction replaced the model's content (it returns the event unprojected when `live_entry.get("content") == result_entry.get("content")`) rather than whether it returned a distinct dict: the rendered-copy branch returns an unmarked copy holding plain text, which the projection used to `json.loads` and raise on before the durable append. Such an event is handed to the stream whole, as any uncompacted result is; a compacted copy over the frame still projects its result, and one whose content is not JSON still raises.

- BREAKING: a development sign-in may approve a practice order on a practice instance, and nothing else at the money boundary changes (Risk's `an-isolated-instance-trades-through-a-stand-in-broker-2026-11-17.md` §9.3). `signed_in_person_may_decide` takes `practice_order_on_practice_instance` (default false; computed only by `money_confirmation.practice_order_on_practice_instance(request, practice_instance)`): with it true a `development` method may approve a money-class call; `unknown` stays refused, Google and denials are unchanged. The money confirmation read at the ask records `practice: true` only when every instruction (each placement preview, the cancel's one) was served by Risk with `practice_order` (exactly `{"sentence": <non-empty string>}`), and carries the sentence on the instruction for the card; never from the call's arguments or meta (`money_confirmation.recorded_practice_order` is the one read of it). The start fact has one origin, the router's `--risk-practice-broker` (refused unless `--backend local`, serving, `--tls-port`, and a verifier trusting exactly one key `isolated-<tls port>`), held by `RuntimeApprovalService(practice_instance=)` and read per decision by the new read-only remote operation `instance.practice_broker` (`ApprovalRequestStore.practice_instance()`; `SQLiteApprovalStore` answers false; the remote client answers true only for the JSON boolean `true`, false on any failure or an older keeper). `_require_decider_may_decide` is now a coroutine taking the vote's `store`. Such a vote's `decision_reason` begins with `PRACTICE_WITNESS_DECISION`; the keeper's trade decision read answers `{"decided": true, "statement": PRACTICE_WITNESS_DECISION}` only for a decision with both those words and a recorded practice order, so a real order's reason that begins with the sentence reads as an ordinary decision. `STORE_METHOD_DISPATCH_COUNT` is 79. `GatewaySubjectAssertionVerifier.key_ids` names the trusted key ids.

- BREAKING: `ControlSkillCatalog` gains `list_unlisted_skill_names()`, and `GET /control/skills` answers `{"skills", "unlisted"}`: `unlisted` names every skill the adapter defines but withholds from the listing (`catalog: false`), each dispatchable by name, so the listing names every skill dispatch accepts. A skill dispatch of a name the adapter does not define answers launch admission's 422 (`{"code": "operation_unavailable", "detail": …}`) instead of a 500: the `autonomous_skill_admission_policy_resolver` contract is to raise `AutonomousLaunchAdmissionRefused` for it, and the generic directory resolver now does.

- A stopped chat turn is recorded and replayed as the caller's stop. The dispatch task now cancels its runner with the stop's cause, so the session log's `interrupted` row reads `caller_aborted` for `POST /chat/cancel` (it read `graceful_shutdown`, the runner's default for a cancel that names no cause; other causes still record the shutdown reason). `SessionContextBuilder` replays a `caller_aborted` interruption where the stopped turn ended, as one assistant turn saying the turn was stopped before it finished and that its request is closed unless the user asks to resume (the same sentence for every path that records `caller_aborted`: a person's Stop, session expiry, a research-file cancel); it is no longer hoisted to the head of the history as `## Previous run interrupted`, nor replayed as a `[Session log]` message in the user's role. Before this, each stopped prompt replayed with no reply after it and the model read earlier stopped prompts as still pending (2026-11-17). Interruptions with any other reason replay as before; logs written before this keep their recorded reason.

- `McpClientManager.get_policy_tool_name` attests a server's routes once per published topology instead of once per ask. Each ask used to rebuild every route binding of the tool's server, and the tools array asks every tool of every live server on each render, so one render cost the square of a server's tool count: 6 s of event-loop time for a 266-tool catalogue, several times per tool call (2026-11-17, the placed runtime's loop starved for minutes). The answer for every name is the rebuilt one. A kept attestation is discarded when publication or shutdown replaces the published definition containers, or when a name-routing map (`_tool_to_server`, `_prefixed_to_original`, `_dispatch_to_original`, `_logical_server_routes`) no longer equals what was attested; an in-place edit inside a published tool definition is seen at the next publication, and `get_server_tool_route_bindings` still attests live.

- BREAKING: `AuthManager.issue_tool_callback_token` and `GatewaySession.tool_callback_token_issuer` are coroutines. A placed runtime states the bearer to its edge in a worker thread, so the event loop keeps serving while the edge answers (the statement is a round trip of up to 10 s to the process that proxies the runtime's own streams, and it ran on the loop). A refused statement still raises the registrar's error from the dispatch and nothing is kept; calls of one turn that arrive while its statement is in flight share that statement and its refusal. `ToolDispatcher` awaits the issuer before a meta-injected MCP call is sent.

- A stop of a chat turn marks, cancels, then tears down (`docs/queue/pane-stop-dispatches-planned-tool-after-stopped.md` *Stop order*). `AgentRunner.request_stop()` sets the stop mark without awaiting; `_cancel_active_turn_runner` calls it in the step that learns of the stop, and the dispatch task cancels the runner before it awaits the disconnect hook (the provider-client close), which is now teardown bounded at 5 s. A stopped run sends no model request, the first attempt included, and a cancel a hook took and returned from still ends the run. A repeated stop no longer leaves the first one's teardown half way. `POST /chat/cancel` answers `{"cancelled", "cancelled_approval_ids", "turn_state"}` when the session had a turn: `turn_state` is how the turn's own log ended, and `cancelled` is false only for a turn that had already completed, which keeps its completed record and its answer (a control chat run is then `completed`, not `cancelled`). The gateway logs `Chat cancel received`, `Chat turn stopped` and `Chat cancel answered`.

- A cancel's confirmation read refuses only a call that names no order (`confirmation_incomplete`, "the call names no order to confirm. Nothing was cancelled."); it composes with `{"order_id"}` alone when the call names no account, else `{"account_id", "order_id"}` as before. A cancel confirmation and each placement preview carry Risk's `logical_account_id`, `account_name` and `account_name_source` when Risk's reply names them, never as `None` otherwise (`money_confirmation._ACCOUNT_FIELDS`; account-handle U-A1).

- A subject assertion may carry a fresh sign-in (`docs/closed/the-edge-records-a-fresh-sign-in-time-and-both-verifiers-accept-the-claim.md`): optional claims `reauth_at` (a strict integer, epoch seconds, Google's `auth_time` verbatim) and `reauth_amr` (a list of strings). Present, each must be a stated value of its type (an explicit `null`, a bool, a float or a string time is `invalid_claims`). `VerifiedGatewaySubject` gains `reauth_at` and `reauth_amr` (a tuple), set only when `reauth_at` is within `-5..300` s of the verifier's clock (`SUBJECT_ASSERTION_CLOCK_SKEW_SECONDS`, `SUBJECT_ASSERTION_REAUTH_MAX_AGE_SECONDS`) and no later than `iat + 5`; outside, the assertion still verifies and sets no re-authentication, and `reauth_amr` without `reauth_at` sets none. The edge's web init records the accepted time as its bearer's `Presence.reauth_at`, which the presence grant it mints carries; a runtime's word or a client's header never sets it.

- BREAKING (`bbed38f3bc76`, `b3ea4301030e`, `b9e56fb0dadb`): `GET`/`PUT /api/approval-policy` answer refusals with a person's sentence in `error` and the name in `code`. A setter's `PersonConnectionError` 403 keeps `code` (`connection_not_live` or `connection_level_refused`), with one sentence per code. An approval store that cannot answer is now this route's own 503 `{error, code, retryable}`: `code` is `approval_ledger_unavailable` (busy, `retryable` true; unownable, false) or `approval_subsystem_unavailable` (no store). Before, a ledger refusal reached the app-wide handler's `{"error": "approval_ledger_unavailable", "detail", "retryable"}` and no store answered `{"error": "Approval subsystem unavailable"}`; a program reads `code`, never `error`.

- BREAKING (`305d9dbcd734`): `ToolQuestion` removes `operation`, `declared_tools`, `essential_tools`, `private_tools` and `servers`; declarations now travel as `skills: tuple[SkillDeclaration, ...]`, with placement in `placement_servers`. The `SessionToolSurface` / `derive_live_surface` / `LiveToolSurface` / `detached_tool_surface` / `coerce_tool_surface` family is removed: entries read their owner `ToolAnswer`, with arrays ordered by `ordered_tool_ids(answer, fold)`; admitted runs use `SealedToolSet`. `LoadSource` no longer accepts `stage_join`, including when parsing stored load records.

- The claim-mint client trusts a gateway by the rule the CLI uses, which now has one owner: `agent_gateway.gateway_address` `gateway_ca_bundle` / `gateway_tls_verify` / `is_loopback_base_url` (an explicit `HANK_CA_BUNDLE` first, then the Office dev certificates for an HTTPS loopback gateway, else the system store). `mint_gateway_user_claim` and `mint_gateway_user_claim_sync` therefore honour `HANK_CA_BUNDLE`, where before a loopback mint trusted only the home dev certificates and ignored it; a CA file that cannot be loaded is a `GatewayClaimMintError` that names no path. `agent_gateway_cli.config` `resolve_tls_verify` and `tls_verify_context` keep their results and call the library.

- BREAKING: a placed runtime's children `mcp` key also carries the starting session's capabilities, never the bundle's when they are more. Before this, a roster person's web session (no capabilities) handed its run's children the bundle's capabilities (`team_workspace_write` and the enrolled writes) through the runtime's own key map. `placed_children_key_row(bundle, run_role, run_capabilities)` keeps only the bundle capabilities the session holds; `placed_children_key_rows` admits one row per (role, capabilities) a session can hold, up to four. `gateway_user_key_entries("mcp", run_capabilities=)`, `get_mcp_user_key_entry(..., run_capabilities=)`, `_narrowed_mcp_gateway_user_keys(..., run_capabilities=)` and the in-process render take it and refuse without it in a placed runtime. The spawn and `run_name_pipeline` pass the session's own capabilities; the signed coverage link asks for every capability (capped at the bundle's), and `live_user_role` for none.

- A placed runtime holds one children `mcp` key per role (`placed_children_key_rows`, `placed_children_key_row(bundle, run_role)`); `_narrowed_mcp_gateway_user_keys(..., run_role=)` hands a run's children the key of the role of the session that started it, never more. A roster owner's web session (`invite`) no longer hands its run's MCP children an `owner` key.
  - BREAKING: in a placed runtime the starting role is required, never defaulted to the bundle's (which on a roster owner is `owner`). `children_role` and `placed_children_key_row` take an exact `owner`/`invite`; `gateway_user_key_entries("mcp", run_role=)`, `user_identity.get_mcp_user_key_entry(..., run_role=)` and `_narrowed_mcp_gateway_user_keys` raise `ValueError` without one. The in-process MCP render (`_prepare_autonomous_mcp_config(..., run_role=)`, `run_name_pipeline`) hands `${GATEWAY_API_KEY}` the serving session's children key. Two sessionless askers name the owner row, which the runtime caps at the bundle's role: a signed coverage link, and `live_user_role`, which asks for the person's ceiling.

- BREAKING: one person, one runtime (`docs/design/one-person-one-runtime-the-web-is-a-door-2026-11-14.md`). A person's keys, relay and web sign-in share one placement in either order; the edge no longer refuses the second door (`runtime_serves_other_identity` remains only for a relay on a `web_only` placement; `sign_in_email_differs_from_keys` for a web email that differs from the roster person's). `parse_roster_entries` refuses non-community rows of one `risk_user_id` that disagree, naming the field. A web session's stated role is `invite`; a roster owner's `owner` never reaches it by the bundle. The router lists stale `roster` placements at start (`stale_placements` in `/health`) and refuses their relay sign-ins and claims until an init re-mints them.

- BREAKING: a batch retry's refusal is one rule at one gate, and it is answered, never recorded (`docs/queue/unix-first-4g-batch-callers.md`).
  - `BatchRegistryProtocol.require_retryable` is removed with no replacement. `POST /api/control/batches/{id}/retry-failed` no longer checks before it dispatches: the controller's gate before a batch is acquired (`BatchRegistry.require_retry_seedable`) is the one check, on every door that can start a retry. A registry fake that defines `require_retryable` drops it.
  - `BatchRetryUnrecordedChildren(batch_id, child_keys, unkeyed_runs)` also names runs stored without a child key (`BatchUnkeyedRun`: `batch_id`, `run_seq`, `ticker`, `stage`, `skill`), and its 409 `retry_unrecorded_children` body gains `unkeyed_runs`. Such a run cannot be preserved, so a retry over its ticker refuses where it was reported `unchanged` and then run again. A child the retry batch itself ran is preserved only by that batch's own stored result, never by an older one from the batch it retried.
  - The refusal is not written to `batch_dispatch_outcomes`: the 409 carries no `X-Batch-Dispatch-Admitted: false`, and the same Idempotency-Key (or `batch-retry-failed-{id}`) is admitted once the stored state allows it.
  - Retry chains retain unchanged unkeyed ancestor runs and name their source `batch_id` in each `unkeyed_runs` entry. Only a stored keyed attempt of the same ticker/stage/skill supersedes that legacy run. A one-time native registry migration removes obsolete recorded `retry_unrecorded_children` rejections so their dispatch keys reach the gate again; other rejections and malformed responses remain untouched.
  - `BatchStoredRecordCorrupt` (a `ValueError`) is the one error for a stored spec, retry ancestry, pipeline result or run row that does not parse; `parse_stored_spec` raises it. The dispatch doors answer it 500 and record nothing, where a corrupt record in a retry chain was a recorded 422. A stored pipeline result with `plan` and no `stage_refs`, a plan node that is not the writer's node, or two rows for one `(track, skill)` is such a record.

- A person connects a channel (Form C §3.2-3.3, `docs/queue/connection-ceremony-routes-at-the-approval-owner.md`). The approval owner keeps the person's connections and one-time codes, and a session is a person's also by a live connection used at its level.
  - Four doors, in the form of `POST /api/approvals/trade-decisions` and each requiring the session's `signed_in_person` (else `403 connection_requires_signed_in_person`, nothing written): `POST {prefix}/approvals/connections/codes`, `GET {prefix}/approvals/connections`, `PATCH` and `DELETE {prefix}/approvals/connections/{connection_id}` (`agent_gateway/connection_ceremony.py`; answers in `docs/http-api.md`). Redemption has no web door.
  - The record (`agent_gateway/person_connections.py`): tables `person_connections` and `connection_codes`, deployment-wide at the keeper and keyed by the person's Risk user id: the keeper's own file `person-connections.sqlite3` beside the per-storage ledgers (`RuntimeApprovalService`, the person being the placement closure's numeric storage id), or the same tables in a gateway's own ledger when there is no keeper. A code is 128 bits as 26 base32 characters, stored only as its sha256, single use, 10 minutes, at most 5 open per person; a code found is spent in every redeem refusal.
  - Five store-port operations, local and remote: `connection_code_mint`, `connection_list`, `connection_set_level`, `connection_revoke`, `connection_redeem` (`connection.code_mint`, `.list`, `.set_level`, `.revoke`, `.redeem`; `STORE_METHOD_DISPATCH_COUNT` 78). The keeper's dispatch sends them to its connection record, not the closure's ledger; a body's `tenant_storage_id` must equal the closure's. `PersonConnectionError` crosses the remote as its own body, by code.
  - The keeper takes no runtime's word for presence. In the placed shape `connection.code_mint`, `.set_level` and `.revoke` take a `presence_grant` (the doors read it from the `X-Hank-Presence-Grant` header) that the keeper consumes before it writes; a missing, unknown, expired, reused, other-storage, other-person, other-op or other-request grant is `connection_requires_signed_in_person` (403) and writes nothing. `RuntimeApprovalService.mint_presence_grant(*, storage_id, risk_user_id, op, request_digest, reauth_at=None)` returns a single-use grant, valid 30 s, bound to `(storage_id, risk_user_id, op)` and to the request: `request_digest` is the sha256 of the canonical JSON of the op's own fields (`person_connections.presence_request_digest`; `api.runtime_approval_service.presence_grant_request(method, path, body)` computes it from a web request), which the keeper recomputes from the target and arguments it acts on. `list` and `redeem` need no grant. An unplaced gateway's local store takes the argument and ignores it: the door's `signed_in_person` is its only gate.
  - BREAKING (keeper first): `ApprovalVote` and `ApprovalRequest` carry `decider_connection_id` (NULL when none; stored beside `decider_signed_in` on `approval_votes` and `approval_requests`, and `set_by_connection_id` on `approval_policy_settings`, each added to an existing ledger at open). `set_approval_policy` takes `decider_connection_id`, so its operation is renamed `setting.approval_policy_set_with_connection`.
  - The store re-checks a vote's and a setting write's connection at decision time (live, the person's own, level admits: a `deny_only` connection never approves); a refusal is `403` with its `code` (`connection_not_live`, `connection_level_refused`) and records nothing. A placed ledger is composed with the keeper's record (`build_approval_subsystem(connection_record=...)`).
  - `caller_kind_from_presence(*, signed_in_person, connection_level=None)`: `human` if `signed_in_person` or the level is `decides`, else `agent`. `GatewaySession` gains `connection_id` and `connection_level`, which no door sets yet. A `deny_only` connection is admitted by name at the decision doors for `approved=False` (`require_decider_caller`) and reads as the person for listing (`approval_view_caller_kind`); its caller kind stays `agent`.
  - BREAKING: with no credentials resolver (the roster-less single-key mode) a session is an `agent`, presence being the only source: chat init and the control session mint no longer read the claimed channel. `caller_kind_for_channel`, `HUMAN_SESSION_CHANNELS` and `AGENT_CLIENT_SESSION_CHANNELS` (`agent_gateway.session`) are removed. A test that decides signs in through `gateway_test_support.signed_in_session` (`sign_in_session`, or `sign_in` for a session built directly).

- BREAKING: a key is access only; a session's caller kind comes from the person's presence, never from a word on the key (Form C §3.1, `docs/design/a-person-connects-a-channel-and-keys-carry-no-holder-word-2026-11-12.md`).
  - `GATEWAY_USER_KEYS` rows no longer state `holder`. `parse_roster_entries` accepts a row with or without it, with any value, and reads nothing from it; the identity it returns carries none. The placed runtime's rows (`placed_own_key_rows`, `placed_children_key_row`, `placed_relay_key_row`) state none either.
  - `ResolverResult.holder`, `KeyHolder`, `KEY_HOLDERS`, `parse_key_holder` (`agent_gateway.auth`) and `caller_kind_for_holder` (`agent_gateway.session`) are removed with no replacement. A resolver states presence with `ResolverResult(signed_in_person=...)`.
  - `agent_gateway.approvals.caller_kind_from_presence(*, signed_in_person, connection_level=None)`, beside `require_human_caller`, is the one function that gives a credentials-resolver session its caller kind (chat init, the control session mint, the relay session): `human` exactly when `signed_in_person`, else `agent`. Until channel connections land, `signed_in_person` (a verified web subject assertion for that init) is the only presence, so a session opened with a plain key on any channel is an `agent`: every approval door refuses it, for approve and deny alike, and so does the approval-setting write (403 `approval_requires_human_caller`). Without a credentials resolver it is an `agent` too (the roster-less entry above).
  - A restored session never carries a recorded `human`: `root_session_restore.restored_caller_kind` is removed, and a session restored without presence is `agent` (a recorded `agent` stays `agent`; an unrecorded kind stays unclassified).
  - An autonomous child's narrowed roster no longer carries or checks a holder: the child is never a person, so its row must be the `channel="mcp"` row, and any other channel is refused (`autonomous spawn refused: ... a child is never a person`).
  - `gateway_test_support.signed_in_session.sign_in_session(app, session_payload)` is the signed-in test session a test uses to press approve or deny; `docs/reference/execution-approval-e2e-protocol.md` names it.

- BREAKING: `SurfaceRow.provides_addin` is replaced by `SurfaceRow.provides`, the set of client route kinds a surface runs for itself, and `SurfaceTable.facts(name, announced_addin_tools=...)` by `facts(name, announced={route kind: tool ids})`, which keeps the kinds the surface provides. A new route kind `client_local` (`agent_workflow_contracts.tool_registration.ToolRouteKind`; `CLIENT_ROUTE_KINDS` names it with `addin_relay`) is a tool the client surface runs on the user's machine; a tool of either client kind is `not_here` with reason `surface` unless the surface announced it. The built-in group `terminal` (kind `terminal`) holds every `client_local` tool. `agent_gateway.terminal_local_tools` holds the three terminal-local tools' definitions and registration fragments (`local_file_read`, `local_file_write`, `local_bash`) and the surface name `terminal_local`.

- BREAKING (security): a placement's approval claim key, runtime channel keys and tunnel-attach proof derive from a per-placement `placement_secret` sealed in its bundle (`user-runtime-credentials.v3`), not from the org claim key. `RuntimePlacementAuthority._bundle_serves` re-mints a bundle whose approval key is not `HMAC(placement_secret, "user-claim-approval.v2")`; the AgentCore `EgressFactory` takes the bundle's sealed approval claim key as its fourth argument, `(identity, storage_id, generation, approval_claim_key, environ)`, and `api.runtime_egress.make_egress_handler` takes `approval_claim_key` instead of `org_claim_key`. A v2 bundle is re-minted at the next generation by the schema-mismatch path on the next start or init, and the router's `signed_claim` door recovers a persisted `ready` row holding one instead of failing.

- BREAKING: `/chat/history` uses `schema_version: 2`, adding `promotion_ref` to every entry. A host-bound `app.state.chat_history_promotion_resolver_for(session, log_path)` returns the addressed resolver; uniquely owned turns publish the first-attach conversation id and durable sequence. Standalone hosts without this capability publish null refs. Version-1 history parsers must migrate with the gateway.

- BREAKING: executable approval bindings, root-turn references and pending queues are keyed by the ask's `approval_id`, never by a provider tool-call id; repeated `call_0` and empty ids remain separate asks. The chat door retains its body and locates by the ask's unique nonce, checking the provider id afterward. Remote operations are renamed without aliases: `executable.read` → `executable.read_for_ask`, `policy.link_executable` → `policy.link_executable_for_ask`, `locator.for_decision` → `locator.for_decision_by_ask`, `executable.park` → `executable.park_for_ask`, and `request.create_or_get_prepared_bm` → `request.create_or_get_prepared_bm_by_ask`; `STORE_METHOD_DISPATCH_COUNT` is unchanged. The transactional ledger migration removes the unique job/provider-id pair, enforces unique binding nonces, and gives bound root refs their exact ask id; unbound legacy refs carry null and locate nothing. An uncarryable row refuses open with `ApprovalLedgerMigrationRefused`, naming its table and key, with the transaction rolled back. Deploy the keeper first: a new runtime refuses an old keeper's unknown new operation, and a new keeper refuses an old runtime's retired operation; both name the refused operation and execute nothing. Old runtimes' gated calls remain unavailable until upgraded.

- BREAKING: `LocalProcessRuntimeBackend` takes a required `checkout` argument (the tree whose `deploy/user-runtime/` it boots); it no longer derives the tree from the package's own location. The user runtime router passes its own tree.

### Fixed

- A turn that a model provider's failure ends (a server error, a dropped connection, an in-stream error event, a rejected request) closes on a typed `error` event: `code: "provider_failure"`, `transient`, `attempts`, `status_code` and `work_retained`, with `error` the one sentence a person reads (whether the failure was temporary, how many attempts were made and, when the session replays its durable log, that the completed steps are kept and a new message continues from them). The provider's own text stays in the runtime log; the event no longer carries an exception repr. Usage-limit and denied-credential terminals are unchanged. `docs/http-api.md` `error`.
- An approved continuation launched on a replacement runtime (after a placement onto a new root) resumes from its parked run's journal under the new runtime's session-log base. `agent_session_log_layout.rebase_v2_session_log_path` names a v2 stream a parked run recorded under the replaced runtime's base by the successor's base, and `AutonomousRegistry.start` applies it to the signed continuation's `session_log_path`; before, the successor opened the replaced root's path, which its Landlock grants do not cover (`AgentSessionLogStorageSecurityError: durable session-log directory chain is unavailable`).
- A run that parks on an approval has its journal (active file, `.meta.json` sidecar and rotated segments) confirmed on the desk replica through the durability barrier before the park commits (`AutonomousRegistry._hold_parked_journal_on_replica`). The file mirror uploads a changed file once a minute, so a crash within that minute left a replacement runtime restoring the journal without the park. An unplaced process asks nothing; a replica that does not confirm leaves the park standing and logs it.
- An approval card never presents a model-supplied planned change as the dispatcher's trusted one. `tool_redaction.DISPATCHER_ONLY_APPROVAL_KEYS` (`planned_change`, `planned_change_trusted`) is the one set of keys only the dispatcher may set (with `confirmation`, which the dispatcher adds at a money call's ask), and a call whose model input carries any of them is refused by name (`dispatcher_only_key`, from `tool_redaction.dispatcher_only_keys_in`) at every entry that prepares a tool call, never silently stripped:
  - `ToolDispatcher.prepare_tool_call` refuses with a `ToolInputPreparationError` (the structured tool error, so nothing runs and nothing is asked) for every tool; no tool takes these keys. The approval display projections no longer strip: their input is already-admitted model input, which holds none of them.
  - `sdk_runner_approval.can_use_tool_callback` denies the call at entry by name, before the SDK runner's redaction, argument hash and `updated_input`.
  - The registered Excel add-in input preparers refuse before the workbook context binds the input: `ExcelToolDispatcher.prepare_tool_call_async` and `bind_product_registered_addin_input_preparer`, which serves `/api/mcp/execute`.
  - Only the trusted-plan branch sets `planned_change` (`approval_review()`) and `planned_change_trusted: True`.
  - The taskpane and the TUI show the planned-change section (taskpane 'Exact planned change review', TUI 'Exact planned change:') only when that flag is `true`.
  - A pending run's `planned_change` is copied only when the flag is `True`.
  - `FmsExecutionAuthorization` drops the flag, as it drops `planned_change`, before digesting the redacted arguments.
- `SQLiteApprovalStore`: a busy ledger (`SQLITE_BUSY` or `SQLITE_LOCKED`) on any operation after open is now `ApprovalLedgerUnavailable("approval ledger busy ...")`, never a raw `sqlite3.OperationalError` reaching a door. `ApprovalLedgerUnavailable` gains `retryable` (`True` for every busy refusal at a store operation, `False` for a ledger the store cannot own); the approval remote carries it in the error body (`StoreExceptionErrorBody.retryable`) and the client rebuilds the same type with the same mark. Doors answer it `503 {"error": "approval_ledger_unavailable", "detail": ..., "retryable": ...}` (`approvals.approval_ledger_unavailable_response`): the chat pending-approvals read and cancel routes now carry `retryable`, the gateway app answers an uncaught `ApprovalLedgerUnavailable` the same way instead of a 500, the control approval vote route no longer turns it into a 409 on the autonomous delivery path, and batch dispatch (`POST /api/control/batches`) and the operator-message route no longer turn it into a 409 or a 500.
- `/chat/cancel` on a session with no active turn ends its store-held waiting asks only for a person (caller kind `human`) or the session's own chat bearer. An agent's control session acting on the session, or a tool-callback bearer, gets the 404 'No active turn for this session' and ends nothing.
- `SQLiteApprovalStore`: two openers of one ledger no longer fail with `sqlite3.OperationalError: database is locked` while one is in schema init (an A48b regression on a ledger not yet in WAL). Schema init now holds the ledger's open/close custody lock across its transaction and the switch to WAL. A busy ledger at the open or in schema init is now `ApprovalLedgerUnavailable("approval ledger busy ...")`, not an unhandled `OperationalError`: the open-side custody acquisition (`_acquire_custody`) waits at most 10 s, and a `SQLITE_BUSY` or `SQLITE_LOCKED` there, after SQLite's 5 s busy wait, is that same refusal. The close-side custody acquisition (`fcntl.flock(parent_fd, fcntl.LOCK_EX)` in `_connection`) still blocks without a bound.

### Added

- The IBKR relay's key is a `relay` key, confined to the relay's own calls. `AuthManager(relay_identities=...)` holds a relay key set (sha256 -> identity) apart from `valid_keys`, and `chat_init` asks `AuthManager.relay_identity` before `validate_api_key`: a relay key must claim `context.channel = "relay"` (else 401 `channel_mismatch`), refuses `resume_session_id` and `fork_from_session_id` (409 `session_resume_refused`, reason `relay_key`), skips the credentials resolver, `on_session_created`, credential binding, capability selection and the approval route, and mints a session of the new `SessionKind` `relay` (role `invite`, no capabilities, caller kind `agent`) with empty `capability_choices`. The kind lives in the session store only, never in the bearer. `AuthManager.verify_token_with_payload`, the one default verify core behind `verify_token` and `verify_token_caller_kind`, refuses a `relay` session with 401 `relay_session_not_admitted`; `AuthManager.verify_relay_token` is the one admit, and `register_session` still refuses the kind. `user_identity_mapping.placed_relay_key_row(bundle)` is a key-family placement's one relay row (none for a web placement), under `derive_runtime_relay_key`; `LocalProcessRuntimeBackend` drops `GATEWAY_RELAY_KEYS` from a runtime's environment beside `GATEWAY_USER_KEYS`.
- Deciding an order needs a fresh web sign-in (approval-settings design §3d, steps 1-3). `GatewaySession.signed_in_person` (default false) is true only for a session minted from a web subject assertion verified for that very init (`ResolverResult.signed_in_person`, set by the credentials resolver and copied by chat init and the control-session mint; in a placed runtime, an init that presented its own placement's `web_key`); never for a roster key, a restored session or a dispatched or child session. `single_user_policy.signed_in_person_may_decide`, beside `role_authorized_for_class`, refuses *approving* a money-class call without it, at the control-plane vote, `/chat/tool-approval` and `POST /api/approvals/trade-decisions`: `403 {"code": "order_decision_requires_signed_in_person"}`, nothing written; denying stays open to any human caller. Votes (`approval_votes`, `ApprovalVote.decider_signed_in`), requests (`approval_requests.decider_signed_in`, `ApprovalRequest.decider_signed_in`) and trade decisions (`trade_decisions.decider_signed_in`) record it (added to older ledgers by ALTER; NULL for older rows; dropped from the remote wire when None). `SQLiteApprovalStore.record_trade_decision` and the remote operation `trade_decision.record` take a required `decider_signed_in`; the keeper must be deployed before its callers. The decision read answers `not_a_persons_decision` for a claim whose vote, or a reference whose row, does not carry a true `decider_signed_in`, and answers not-answered (`ledger_schema`) for a ledger without the new columns.

- `agent_gateway.gateway_user_roster.parse_roster_entries` is the `GATEWAY_USER_KEYS` row rules as one pure function (lifted unchanged from `api/auth.py`'s `_load_per_user_keys`); the gateway and `scripts/provision_ai_excel_addin_ssm.py` call it.

- The keeper answers Risk's trade decision read (keeper-records-trade-decisions Part 3, `docs/design/the-keeper-records-and-answers-trade-decisions-2026-11-12.md`).
  - `RuntimeApprovalService.read_trade_decision(storage_id, request) -> TradeDecisionAnswer` (`api/runtime_approval_service.py`, with `TRADE_DECISION_DEADLINE_SECONDS` 0.25, `TradeDecisionReason` (the nine reasons), `TradeDecisionRequestMalformed` and `TradeDecisionNotAnswered`) answers `{"decided": true}` or `{"decided": false, "reason": R}` for one instruction, by a claim handle `{"kind": "claim", "approval_id", "claim"}` or a reference handle `{"kind": "reference", "reference"}`, checks in the page's order. The question is Risk's wire exactly: `user_id`, `act`, `handle`, `instruction_id`, `instruction_sha256`, and for a placement `disclosure_version` and `disclosure_sha256` (a cancel carries neither); any other key set or a missing or unknown `kind` is malformed, while a well-formed value that is not the recorded one is a refusal, never a malformed request. It is keyed by `storage_id` alone and never binds, composes, audits, writes or migrates: a worker thread reads the committed ledger on its own `mode=ro` connection, SQLite is interrupted at the deadline or when the caller is cancelled, and a ledger without this revision's columns or tables, a migrating storage, a busy or malformed file or the deadline raises `TradeDecisionNotAnswered`. A storage with no ledger answers `unknown_handle` and creates nothing. The claim is compared with `hmac.compare_digest` and appears in no log line or exception text.
  - `gateway_test_support.trade_decision_support` writes the states the read tells apart through the real writers (`record_approved_money_call`, `record_web_decision`, `record_pending_money_call`, `record_agent_decided_money_call`, `record_other_users_money_call`).
  - `SQLiteApprovalStore.record_trade_decision` also completes the audit entries that earlier decisions of the tenant still owe (`audited_at` NULL). A sweep runs as a background task on the store's loop after the call has answered, so it never delays or changes the answer; one sweep runs per tenant at a time, and `wait_for_audit_sweeps()` awaits the running ones. It takes up to 10 rows with `audit_attempts < 5`, fewest failed attempts first and then oldest, and builds each entry as the original would have been. A failure to build or emit counts against the row in the new `trade_decisions.audit_attempts` column (added to a Part 2 ledger at open) and is logged by error class only. A row that has failed 5 times is logged once by its reference ("owed audit abandoned after 5 attempts"), is not retried by the sweep, and is completed only by a resend of its own `confirmation_id`. Still at least once. The approval service awaits the running sweeps before `begin_migration` returns and before `stop` ends its loop. The decision read does not use `audit_attempts`.
- A person's web-started trade decision is recorded by the approval owner (keeper-records-trade-decisions Part 2, `docs/design/the-keeper-records-and-answers-trade-decisions-2026-11-12.md`).
  - `POST {prefix}/approvals/trade-decisions` (`agent_gateway/trade_decisions.py`, mounted beside `/chat/tool-approval`) takes `{confirmation_id, act, instructions}` on a session bearer only: a chat or control-plane session, a human caller (`require_human_caller`). A missing or invalid bearer is `401`, and claim headers without a bearer are `401` too. The tenant, user and channel are the session's, never the body's. It answers `200 {decision_reference}`, `422` for a malformed body or `confirmation_id_reused`, `403` for a non-human caller, and `503` `keeper_not_ready` (the keeper predates the op) or `record_not_answered` (the 5 s deadline passed; the write is idempotent on `confirmation_id`, so the retry finds it).
  - New store op `trade_decision.record` (`record_trade_decision`; `STORE_METHOD_DISPATCH_COUNT` 72 to 73) writes the new `trade_decisions` table in one transaction. A recorded `confirmation_id` returns its original reference and writes nothing, even when superseded; the same id with another act or instructions is refused as `TradeDecisionError("confirmation_id_reused")`, which crosses the approval remote as its own coded body like `RootTurnRecordError`. A new confirmation supersedes every earlier live decision of the same user in the tenant covering any of its instruction ids, found through the `trade_decision_legs` index. The audit entry `trade_decision_recorded` is written after the commit and then marked by `audited_at`; a failed write leaves it NULL and the retry with the same `confirmation_id` writes it (at least once: overlapping retries or a crash between the write and the mark may write it twice, each naming the same reference). It carries the reference, act, instruction ids and digests and the confirmation id.
  - `approval_remote.is_unknown_operation_refusal(exc, operation)` names a keeper's by-name refusal of an operation it predates.
- An approval request records what a money call asks the person to decide (keeper-records-trade-decisions Part 1, `docs/design/the-keeper-records-and-answers-trade-decisions-2026-11-12.md`).
  - `ApprovalRequest` gains `trade_act` (`place_order` or `cancel_order`) and `trade_instructions` (`TradeInstruction` tuple of 1 to 50: `instruction_id`, `instruction_sha256`, then `disclosure_version` and `disclosure_sha256` for a placement or `expires_at` for a cancel). Both are `None`, or both set and valid together; `TradeRecord` is their canonical JSON form (`to_json`/`from_json`).
  - The ledger stores them in one nullable column, `trade_record_json`, added to an existing ledger at open; a request is immutable, so `create_or_get_by_approval_id` returns the first record. The remote wire carries both as optional keys the encoder drops when `None`, so an older runtime never sees them.
  - `run_approval_lifecycle` and `build_approval_request` take an optional `trade_record`; the money-call ask passes one (money-calls S3, below). The `request_created` audit entry of a request with a record carries `trade_act` and each instruction's `instruction_id` and `instruction_sha256`, and nothing else from the record.
  - The act is declared per tool, never defaulted: `ServerPolicy.trade_act_by_tool` (the catalog's `PORTFOLIO_TRADE_ACTS`, keys equal to `PORTFOLIO_IRREVERSIBLE_TOOLS`) is read through `server_policies.get_trade_act` and `approval_policy.trade_act_for_tool(tool_name)`, which returns `None` for a tool with no declaration.
- BREAKING: a money call's approval card is what Risk served at the ask, never what the run saw (money-calls S2).
  - **The read.** When a call of class `irreversible` to `execute_trade`, `execute_option_trade`, `execute_futures_roll`, `execute_basket_trade` or `cancel_order` is about to raise an approval ask, `ToolDispatcher._run_approval_lifecycle` reads Risk through the call's own MCP client, under the identity and meta the call carries. That is the one place every capturing route's ask passes, a delegated child's included. Both reads are on `portfolio-reads-mcp` and never model-facing:
    - `get_trade_confirmation(preview_id)`, once per preview id. A basket's `preview_ids` is parsed as Risk's `parse_list` reads it.
    - `compose_cancel_confirmation(account_id, order_id)`, once per ask.
  - **The field.** What Risk served goes on the ask as `confirmation`: `tool_input.confirmation` on the `tool_approval_request` event, and in the recorded request's `tool_args_redacted`.
    - For a placement: `{act: "placement", tool, disclosure: {disclosure_body, consent_line, version, disclosure_text_sha256}, previews: [{preview_id, instruction_sha256, is_executable, ...Risk's figures with its fee_unknown and execution_price_uncertain marks}]}`. Never the document's `content_sha256`.
    - For a cancel: `{act: "cancel", tool, instruction_id, instruction_sha256, expires_at, account_id, provider, brokerage_order_id, order, order_statement}`, with no disclosure.
    - `confirmation` joins `tool_redaction.DISPATCHER_ONLY_APPROVAL_KEYS`, so a model can never supply it, and it is set after the arguments are hashed.
  - **The refusal.** A call whose confirmation cannot be had is refused as `confirmation_unavailable`. No ask is raised, nothing is parked, and a basket is refused whole when any preview fails. `data.reason` is one of:
    - `risk_unreachable`;
    - `preview_not_found` or `preview_invalid`;
    - `preview_not_executable`, with Risk's `risk_status`;
    - `cancel_not_confirmable`;
    - `confirmation_incomplete`, with Risk's `risk_message`.
  - **Removed.** The event-log preview lookup in `approval_enrichment.py` is deleted, with the preview-lifetime cap on the ask's `expires_at` that read it:
    - `effective_trade_approval_expiry_seconds`;
    - `ToolDispatcher._effective_trade_approval_decision` and `SDKRunner._effective_trade_approval_decision`;
    - `effective_trade_approval_decision_fn` on `run_approval_lifecycle`;
    - `event_log` on `redact_for_approval_request` and `enrich_trade_approval_args`.
    The strip of model-supplied summary fields stays, and now covers `cancel_order`.
  - **Rollout.** Roll out with the Risk revision that serves the two reads. Until then every money ask is refused as `risk_unreachable`.
- BREAKING: a money call's request records what Risk served, and the cancel names it to Risk (money-calls S3).
  - **Recorded at the ask.** `ToolDispatcher._run_approval_lifecycle` builds a `TradeRecord` from the confirmation it read and passes it to `run_approval_lifecycle(trade_record=...)`.
    - A placement records one `TradeInstruction` per preview: `instruction_id` (the preview id), `instruction_sha256`, `disclosure_version`, and `disclosure_sha256` from the disclosure's `disclosure_text_sha256`.
    - A cancel records one: `instruction_id`, `instruction_sha256`, `expires_at`.
    - The act is `trade_act_for_tool` of the canonical tool name. It is read before Risk, so an undeclared tool composes nothing.
  - **Refusals, with no ask, nothing parked and nothing sent** (`money_confirmation`). Neither is a wire reason.
    - `money_call_without_declared_act`: a money tool whose registration declares no act.
    - `money_call_without_record`: a confirmation that is not for the declared act, or that the record refuses (a digest that is not lowercase sha256 hex, or an `expires_at` that is not an instant with a timezone).
  - **The parent holds the act.** `create_delegated_autonomous_approval` re-derives the act from the parent's own declaration of the canonical tool before any row exists. It refuses by raising `MoneyConfirmationRefused`, which fails the run loudly:
    - a child request whose `trade_act` differs (`money_call_act_differs`, also for a record on a tool that declares none);
    - a money tool that carries no record (`money_call_without_record`, `money_call_without_declared_act`).
  - **The cancel key.** `_call_mcp_tool` sets `hank/cancel-instruction-id` for a cancel from `trade_instructions[0].instruction_id` of the executing approval's request, carried on the claim (`_ExecutionClaim.cancel_instruction_id`).
    - For a delegated child it comes from the signed continuation's `decision_request`.
    - It never comes from arguments or the caller's `meta`.
    - A cancel whose request recorded no instruction carries no key, and Risk refuses it.
  - **A late cancel.** A cancel approved after its recorded `expires_at` is refused before send as `instruction_lapsed`, a gateway refusal and not a wire reason, with nothing claimed. The clock is `approval_policy.utc_now`.
    - On the chat door the check runs before `claim_original_call` claims.
    - On the delegated path `AutonomousRegistry.continue_approval` runs it before `start()`, so no successor is spawned and the binding stays unclaimed. It records the refusal (`store.record_continuation_refusal`, `reason_code` `instruction_lapsed`, `resolvable_by_retry=False`), ends the parked source run as `failed` with that reason, and answers `not_restorable` with the refusal.
  - **One compose per ask.** No path re-raises a still-pending money ask through `_run_approval_lifecycle`. A call re-dispatched after a restart is a new ask, with its own approval id and its own compose. The only resume entry (`resume_approval_request`) serves the BusinessModel plan.
  - **Rollout.** The keeper's decision read first, then every runtime with S1 to S3, then Risk's check. `gateway_test_support.money_call_claim_support.declare_money_policy` declares the money tools' class and act on a test host policy.
- `WriterRecord` gains `held_namers: list[HeldNamer]` (`HeldNamer`: `path`, `reason`, `since`, `passes`: the whole `UPLOAD_INTERVAL`s held) and `degraded()` (a namer held `HELD_NAMER_DEGRADED_PASSES`, 3, of them: about three minutes). `desk_sync` writes the key only while a namer (a corpus ledger or model-document binding) is held, rewrites the record only when the held set or the degraded bit changes, and while one is held the file mirror deletes nothing from the replica. Older parsers with `extra="forbid"` refuse the key, so roll the gateway package out with the image's `desk_sync`. The router's `GET /api/health/ready` carries `degraded_desks`, the count of desks whose record is degraded (the ids go to the router log only).
- `RestoreEpoch` (desk_sync's restore start record) gains `torn_corpus_versions: list[TornCorpusVersion]` (`corpus_id`, `corpus_version`, `reason`; empty when absent). `desk_sync restore` writes the key only when the restored desk's `corpora/<id>/versions.json` names a sealed version whose tree is absent or does not verify, or a ledger does not decode (`corpus_version` is then null): restore completes and edits nothing, and its stderr names the same entries. Older parsers with `extra="forbid"` refuse the key, so roll the gateway package out with the image's `desk_sync`.
- `CommercialClaimVerifier` (`verify_for_work_start`, `verify_for_irreversible_submission`, and `recheck_verified_for_irreversible_submission`) now enforces `claim.manifest_version in trust.manifest_versions` (and `claim.environment == trust.environment` on token-free recheck). A signed claim naming a well-formed manifest version outside the configured trust set raises `CommercialClaimError("manifest_skew")`. `CommercialWorkStartGate` surfaces this as `403 commercial_work_authority_invalid` with `manifest_skew` in the work-start message, or `403 commercial_irreversible_authority_invalid` with the existing generic invalid-or-expired message on irreversible recheck.
- `LocalProcessRuntimeBackend`'s confirmed stop also counts a process that descends from the placement's epoch as the epoch's, not only one that carries the token: a run tool's subprocess started with a curated `env={...}` no longer outlives a confirmed stop. Every same-user process that predates neither the placement nor itself is judged by its parent chain (a token-carrying or group-member ancestor: the epoch's; another uid, this edge, a zombie or a pre-placement ancestor: not; an untokened or unreadable ancestor: keep walking). A readable, untokened process whose chain ends at init is not the epoch's. `stop` records the epoch before it terminates anything: it SIGSTOPs the placement group's members, every token carrier and every untokened or unreadable descendant of either, re-censuses until a pass adds none, keeps each member's pid and create time, and resumes them all. The gateway then shuts down gracefully on the group's SIGTERM, ending its own runs (`Process terminated during gateway shutdown`, `shutdown_requested`, the run child's SIGTERM grace) as it did before the census fix, which had SIGKILLed the run sentinels first. After the group is gone, `stop` freezes and SIGKILLs every still-alive recorded member, matched by pid and create time (a reused pid never matches), plus every current token carrier and its untokened or unreadable descendants, and re-checks within a bound. A scrubbed `setsid` child of the group is thus found through the parent that was alive when it was recorded. The accepted residual: a child forked during the gateway's graceful drain (its whole SIGTERM grace) escapes only if it scrubbed the token, is outside the group (a sentinel's child already is; no `setsid` is needed) and was reparented before the final census.
- For `15b4ea5ba5`, which landed without an entry: the placement store records a confirmed stop durably (`confirmed_stops`, in `runtime_host.sqlite3`; `stop` writes it only after the group and epoch sweep confirm, `start` consumes it in one transaction before the restore), replacing the in-memory dict. A bundle carries `placement` (`local`/`agentcore`, minted by the backend class) and, from the local backend only, `predecessor_stopped_generation`: the generation whose stop was confirmed, handed only when `start` passed `--takeover-epoch` for it and won a `termination_proven` takeover. `bundle_from_json` refuses the field on a non-local placement, after any other takeover, with a fence, or at or above the bundle's own generation.
- BREAKING: every approval vote stores the caller kind of whoever cast it. `ApprovalVote.caller_kind` and `ApprovalRequest.decider_caller_kind` are `"human" | "agent" | None`, with no stored or wire default, so a vote recorded before this change, an `auto_approved` row, the launch authority's own vote and a vote from a peer that sends no field all read as not a person's. Both doors pass the kind `verify_token_caller_kind` returned for the voting bearer, and the shared vote writer requires it. `decided_by_person(request)` is the one reader. It reaches remote readers through the existing request-returning port ops, so no op is added and `STORE_METHOD_DISPATCH_COUNT` is unchanged. Roll out keeper first: an older keeper's strict decoder refuses a vote carrying `caller_kind`, while the keeper leaves `decider_caller_kind` out of every request it returns that has no recorded kind (a missing key reads as `None`), so a runtime from before this change decodes every request a new keeper returns unless a runtime with this change recorded a kind on it. `authorization_mode` says how a request was to be authorized, never who decided.
- Both vote caller-kind fields are a closed set parsed once: `approval_policy.parse_vote_caller_kind` runs at `ApprovalVote` and `ApprovalRequest` construction (so the remote decoder and every row read pass through it) and names the field in `ApprovalCallerKindError` (a `ValueError`) for anything but `"human"`, `"agent"` or `None`. A corrupt stored value is never read as "not a person's". `SQLiteApprovalStore` guards `approval_votes.caller_kind` and `approval_requests.decider_caller_kind` with a BEFORE INSERT and a BEFORE UPDATE trigger each (SQLite cannot add a CHECK to an existing column), created at open in their own transaction, and refuses the open, naming the column, when a stored row already holds another value.
- `ApprovalRequestStore.record_continuation_refusal` and `clear_continuation_refusal` (remote operations `request.record_continuation_refusal`, `request.clear_continuation_refusal`; `STORE_METHOD_DISPATCH_COUNT = 72`) and `ApprovalRequestLocator.continuation_refusal` retain A60 commercial re-authorization refusals without changing the saved vote or delivering the parked continuation. Rollout: the keeper first. A keeper that predates this revision rejects the two new remote operations by name (never failing open), and ordinary approvals with no recorded continuation refusal do not invoke `request.clear_continuation_refusal`.
  Accepted A60 §3: `shared_commercial_state_dir(services_root, storage_id)` locates `<services_root>/commercial/<storage_id>`, outside runtime and desk state. Routine `deploy_ec2_gateway.sh` performs no backfill. The explicit stopped-window `python -m agent_gateway.work_authorization_consumption backfill-pre-start-facts` requires `COMMERCIAL_GATEWAY_ENABLED=true` and `--risk-metered-authorizations 0`, counted on Risk in that window and recorded in `docs/qa/`. Its no-production-issuer basis (`eaeb74158`) expires when Part 3's production issuer lands; nonzero counts refuse without advice to substitute zero.
  `--topology unplaced --data-dir <USER_DATA_DIR>` discovers configured runtime-owned inputs and refuses `HANK_PLACEMENT_OWNER=edge` as well as target directories carrying the shared-tier `gateway/placement-owner.json` marker, a placement-host `runtime_host.sqlite3`, placed user-data under that registry, or the EC2 edge data/placement-registry host pair, even when the operator shell has no placement-owner variable. Malformed, unreadable or symlinked owner markers refuse before any store is created. `RuntimePlacementStore` stamps `runtime_host_meta.placement_kind` write-once (`PlacementKindConflictError` on mismatch), and `--topology placed-local --placement-root <services_root>` performs a read-only census requiring `runtime_host_meta.placement_kind == 'local'` when `runtime_host.sqlite3` is present (refusing unstamped registries until the router starts once on this revision with its `--backend`), `runtime_placements.backend == 'local-process'`, and `bundle_from_json(<storage_id>/bundle.json).placement == 'local'`, refusing any `agentcore` placement root, unstamped `runtime_host.sqlite3` registry, or malformed bundle before creating any store. It reads registry and numeric user directories, resolves each storage id's approval ledger, autonomous database and session journals through their placement owners, and independently records pre-cutoff unmetered start facts with one cutoff. Legacy `<placement_root>/<id>/commercial` refuses that user by name and path, migrating nothing (C1 `5250e6fc0a` Condition 2); other users complete. `--if-absent` preserves completed users and permits retrying refused users without rewriting successful stores, but never bypasses an explicitly nonzero count or the enabled precondition. `--topology placed-agentcore` and router AgentCore commercial work refuse until shared-tier commercial egress exists in Part 3. Backfill never runs on read or resume; metered authority at or before cutoff refuses atomically.
  The backfill stamps `billing_mode='unmetered'`, `basis='pre_start_fact_backfill'` and `cutoff_at` onto root turns, runners and autonomous runs admitted strictly before cutoff. Post-cutoff work without a recorded start fact still refuses as `reservation_not_found`. The production gateway independently rejects any `dev`-stamped work authorization: `WorkAuthorizationVerifier` requires `payload["environment"] == trust.environment`.
- Pre-start backfill validates complete database inputs and real session-log envelopes, including rotated segments and coexisting v1/`.session-log-v2` streams, before recording any start facts; malformed inputs refuse atomically. Configured session-log roots come only from `AGENT_SESSION_LOG_BASE_DIR` and `AGENT_SESSION_LOG_DIR`, not gateway process logs. Placed-local census reads the backend-owned `runtime_host.sqlite3` without rewriting it or recreating absent user-data directories. Restoring a child continuation without admitting a new root turn preserves that turn's recorded billing mode.
- BREAKING: a human caller lists and decides any ask of the same user on any channel at the control door; an agent caller keeps the channel and delegation listing and still decides nothing. `POST /chat/cancel` ends the turn and terminalises its asks that are still pending as a lifecycle cancellation (`turn_cancelled`), never a vote, and answers `{"cancelled": true, "cancelled_approval_ids": [...]}`; an ask a person already decided, and the persistent grants it made, are left as they are, and the turn is cleared only after its asks are terminalised, so a store failure leaves the turn in place for a retry. The lifecycle cancellation and fence ops admit `expected_run_id=None` for an interactive ask, compared null-safe (`run_id IS ?`). That is a widening: a string matches exactly the rows it matched before, so the ops keep their names. Roll out keeper first. An older keeper decodes those ops' `expected_run_id` as `str` and answers a `None` as a malformed payload, so `/chat/cancel` of an interactive ask placed against an older keeper leaves that ask pending: no clock expires a held approval, so it stays pending until a person decides it or it is cancelled once the keeper is updated.
- `POST /chat/cancel` on a session with no active turn (a parked turn's `active_turn` is cleared 60 s after its terminal event) ends that session's asks still pending, read through `list_pending_session_approvals`, by the same lifecycle cancellation, and answers 200 with their ids. It answers 404 only when the session holds neither a turn nor a pending ask. An ask with no root-turn binding and no published nonce is not found by that read and is not cancelled this way.
- `ApprovalRequestStore.list_unacknowledged_approved_requests_for_run(user_id, request_id, run_id, session_id)` reads a run's approved asks that have neither an acknowledged delivery nor a claimed/completed executable binding. Operation `locator.list_unacknowledged_approved_for_run` is the 68th store method. Roll out keeper first: older keepers refuse the new operation name. Cancellation fences persistent grants using these store-owned rows, not run event projections; an absent approval store reports `not_yet_closed` with reason `approval store unavailable`, including ended-run cleanup.
- `control_plane.batches.BatchRegistryProtocol` declares the batch control registry contract. Frozen, slotted `BatchChildOutcome` and `BatchChildCancelOutcome` records carry registry-owned retry and cancellation classification; the HTTP control plane renders these records and calls required registry methods directly, including `close()`, without capability probes or fallback branches.
- The run owner holds the epoch facts its placement handed and stamps each run with its writer epoch. `completion_reads.HandedEpochFacts` and `handed_epoch_from_bundle(bundle)` read them from the `UserRuntimeCredentials` bundle (None when the bundle names no `took_over` or no `predecessor_released`); `create_gateway_app` loads the bundle through `load_user_runtime_credentials(os.environ)` (`server.handed_epoch_from_environment`; an unplaced process holds None) and passes `AutonomousRegistry(handed_epoch=...)`. A run's first row is written with `writer_epoch` and `took_over` (`AutonomousRunStore.insert(..., writer_epoch=, took_over=)`; both NULL when none was handed), later writes never change them, and rehydrate loads them from the row onto `AutonomousTask.writer_epoch` / `took_over`.
- `agent_gateway.desk_durability`, the gateway's side of the hosted desk durability channel. `require_desk_durable(*, files=(), database=(), environ=None)` asks `deploy/user-runtime/desk_sync.py` (which names its Unix socket in `HANK_DESK_DURABILITY_SOCKET`) to put the named desk files (`DeskFile(path, sha256)`, uploaded now with a SHA-256 checksum) and then the named databases (confirmed against the database's own WAL, Litestream's local LTX files and `litestream ltx -level all -json`; Litestream serves no control socket, and a WAL with no committed frame is confirmed only once Litestream has read the live WAL generation) on the replica, and returns `DeskDurable(epoch, replicated_txids)`; a timeout, a refusal, a connection failure or any reply but a well-formed `status: "ok"` naming the writer epoch raises `DeskNotDurable`. With the variable absent in an unplaced process (a local or shared-host gateway with no placement identity) it returns `None` and contacts nothing; a placed process with no channel (a placement that runs no replicator, which is not a supported state for a save) raises `DeskNotDurable(kind="channel_missing")`. The timeout is sized to the bytes named (`desk_barrier_timeout`). `flush_desk_durable(socket, desk_bytes=)` is the whole-desk barrier; `desk_durability_socket_path(private_dir)` names the socket; `desk_tree_bytes(root)` sizes it.
- `LocalProcessRuntimeBackend.stop` and `AgentCoreRuntimeBackend.stop` take `require_durable=False` (the `RuntimeBackend` protocol is unchanged): with it a live placed runtime's whole desk (every changed file, then every database) must be on the replica before the stop, else `DeskNotDurable` is raised with the runtime, its routing row and its epoch untouched. The local backend asks `desk_sync`'s channel (and passes `--durability-socket` to `desk_sync replicate` when it has a Litestream binary); the AgentCore backend sends the adapter a `flush` control and waits for its answer (`DESK_FLUSH_ACK_SECONDS`). `replace()`, and `start()` over a placement it must re-mint, stop with `require_durable=True`. A runtime that is not running, has no replicator, or the edge holds no tunnel to, is not asked.
- `LocalProcessRuntimeBackend`'s confirmed stop also requires that no live process of the user carries the placement's epoch token, so a run's sentinel (its own session, outside the placement's process group) can no longer outlive a stop that a takeover then relies on. `start` exports `HANK_PLACEMENT_EPOCH_TOKEN` (`child_environment.PLACEMENT_EPOCH_TOKEN_ENV`; a hash of the placement root, storage id and generation, so a reloaded backend recomputes it) into the placed gateway, and the name is in every child projection (the autonomous child's, `run_bash`'s, `code_execute`'s and a stdio MCP server's), so a sentinel, a tool command and what any of them leaves behind with `setsid` keep it; a command that scrubs its environment (`env -i`) carries none and escapes the sweep, and a Docker code-execute cell is dockerd's, ended by `docker rm -f`. After the group is empty, `stop` SIGKILLs every process carrying the token and re-checks for `EPOCH_PROCESS_SWEEP_SECONDS` (5 s); a zombie counts as gone. A live same-user process whose environment cannot be read (Linux: a non-dumpable process denies `/proc/<pid>/environ`, as a contained autonomous child, `systemd --user` and `sshd: user@notty` do) is decided by what is readable of any process: created before the placement started (`started_at`, less `EPOCH_CLOCK_SLACK_SECONDS`) or a descendant of a process of another uid or of a readable process without the token, it is not the epoch's; a descendant of a process carrying the token is the epoch's and is killed with it; an orphan of init that is neither leaves the stop unconfirmed, so the next `start` takes the lease by expiry or refuses. `_kill_epoch_processes` takes the placement's `started_at`.
- An in-process `run_agent` child loads only inside its available set through its own `SealedToolSet` and `McpActivationFold`. Admission seals the grant and its `on_demand_tool_ids`; the tools array is the grant minus on demand, then its own loads. Unloaded calls are refused with their load call. Chat loads are durable `tool_load` events carrying the `LoadRecord` under `load` beside `task_id` and `sub_agent_id`; replay selects the lineage's exact task/sub-agent parties. The snapshot's provider definitions always win over load records. The sink runs before the load takes effect, so a failed durable write refuses the load.
- A killed autonomous child's run reads what its reaper observed. `AutonomousRegistry`'s reaper records `AutonomousTask.process_reap` (`completion_reads.ProcessReap`: the sentinel-reported child exit status, `process_reaped`, `group_kill_confirmed`, and `unresolved_calls` read from the run's call rows, each carrying its risk class and its approval row's answer) for every run it settles, persisted in the terminal manifest. `read_workflow_completion` with no child report and a confirmed reap reports the runner gone, the journal closed, detach `ended_by: reaped_runner`, `obligations` `OBLIGATIONS_ENDED_WITH_REAPED_RUNNER`, and `CompletionRead.unknown_calls` for interrupted calls no owner's record decides; children read no live process only when no interrupted call is unknown. `ShutdownWindowExpiry` is schema 2 (the window only; the reap fields moved to `ProcessReap`); a stored schema-1 expiry loads as both. Runs settled before this record stay unknown.
- `ApprovalRequestStore.list_pending_requests_for_run(user_id, request_id, run_id, session_id)` reads one run's `pending_user` rows by the rows' own identity columns (`SQLiteApprovalStore`, pure read). It is the 65th store method of the approval remote contract: operation `locator.list_pending_for_run` in `ApprovalRemoteOperation` and `OPERATION_METHODS`, `BoundApprovalRemoteClient` and `RemoteApprovalRequestStore` carry it, and `STORE_METHOD_DISPATCH_COUNT` is 65. An approval service older than this revision answers the operation `400 malformed_envelope`; the client raises `ApprovalRemoteProtocolError`.
- `ApprovalRequestStore.list_job_approvals(tenant_storage_id, job_ids)` reads a tenant's open requests (`created`, `pending_user`) and its `expired` requests that still hold an executable binding, each with its `ApprovalRequestLocator`, ordered by `requested_at`, then `approval_id` (`SQLiteApprovalStore`, pure read). `job_ids` select no row: a binding of another tenant that names one of them refuses with `ApprovalExecutableBindingError("tenant_mismatch")`, as does a row whose binding's tenant is not its request's. It is the 66th store method of the approval remote contract: operation `locator.list_job_approvals` in `ApprovalRemoteOperation` and `OPERATION_METHODS`, `BoundApprovalRemoteClient` and `RemoteApprovalRequestStore` carry it, and `STORE_METHOD_DISPATCH_COUNT` is 66.
- `approval_store.ApprovalLedgerUnavailable`, a `RuntimeError`, is what `SQLiteApprovalStore` raises when its ledger file or directory is missing, not a regular file, replaced, or of unsafe ownership, mode or identity (at construction and on every connection), or the ledger will not enter WAL mode; these were plain `RuntimeError`s. The approval remote contract carries it as its own store exception (`StoreExceptionErrorBody.exception` `ApprovalLedgerUnavailable`, status 503), so `BoundApprovalRemoteClient` raises the same type a local store does. `list_job_approvals` also refuses `tenant_mismatch` when a binding naming an asked job id sits on another tenant's request.
- `task_registry.TERMINAL_TASK_STATES` (a `frozenset` of `TaskState`) is the public set of task states that have ended; it replaces the private `_TERMINAL_STATES`, and the jobs projection reads child liveness from it.
- Session run attribution: `/api/chat/init` and `/api/control/session` take `context.run = {case, purpose, agent}`; `GatewaySession.run_attribution` records it (an absent field defaults to `none`/`unknown`/`unknown`; a present run that is not an object, carries an unknown key, or has a present `null` or value outside `[A-Za-z0-9._-]{1,200}` is refused with 422 before session mutation; a well-formed value is case-folded, never truncated), the session log's `attach` event writes `run` beside `user_id`/`channel`/`api_key_hash` (resume ownership still reads only those three), `child_gateway_session`, dispatched control runs, and a detached autonomous child (handed `run_attribution` in the signed `AutonomousLaunchEnvelope`) inherit it, and every `api_spend_events` row the session's runs book carries `run_case`, `run_purpose`, `run_agent` in `attrs_json` (`session-attribution-clients-send-context-run`). `run_context_from_env` is the one reader of `AGENT_NAME`, `HANK_RUN_CASE`, `HANK_RUN_PURPOSE` for clients and refuses present non-empty non-slug values.
- An autonomous child reports its own completion facts. At exit `AutonomousChannelEventOwner` observes each runner `create_session_objects` bound to it (`completion_reads.observe_runner_completion`: journal, durable session log, task registry, background and session obligations) and sends them as `child_completion` on its root terminal, covered by the channel ACK; a report that does not fit this child's stream — one frame, the aggregate byte total, the event count, or the JSON nesting bound — is sent as status `exceeds_frame`. `AutonomousRegistry` strips the report from the projected terminal, keeps it on `AutonomousTask.child_completion` once the ACK lands, persists it in the task manifest and rehydrates it (a stored report that fails `ChildCompletion` is status `malformed`). `read_workflow_completion` returns the child's `journal`/`durable`/`children`/`obligations` once the terminal manifest is committed and exactly one runner was reported, with `consistency` from the child's observation and `pending_approval` from the gateway's refs; otherwise it returns the subprocess unknowns plus one named reason (`child_completion:missing|malformed|exceeds_frame`, `terminal_manifest:uncommitted`, `child_completion:runners:<n>`).
- Owner-scoped run reads: `AutonomousTask.is_owned_by(owner_user_id)` is the ownership rule; `AutonomousRegistry.run_for_owner(control_run_id, owner_user_id)` answers another owner's run as missing (`None`), and `AutonomousRegistry.runs_for_owner(owner_user_id)` lists one owner's runs. The run-owner functions in `control_plane/runs_helpers.py` (`dispatch_autonomous_run`, `read_autonomous_run`, `list_autonomous_runs`, `send_autonomous_operator_message`, `resume_autonomous_run`, `cancel_autonomous_run`) read through them. `AutonomousRegistry.start` refuses a caller-supplied `control_run_id` that already names a run with `DuplicateControlRunId` (HTTP 409 on `/api/control/runs`).
- A control run can be launched for a job, and a resumable run can be paused. `dispatch_autonomous_run(..., job_id=None)` refuses an id off `parse_job_id` (`InvalidJobId`, 422) before anything starts and carries a valid `job_<32hex>` through `AutonomousRegistry.start` into the dispatch `root_context`, the signed `AutonomousLaunchEnvelope`, the admitted operation, the approval executable binding and the task manifest. `AutonomousLaunchEnvelope.run_job_id` is the id the run executes under (a parked approval's continuation, else the launch's job id, else the run's task id); a resumed successor inherits its predecessor's job id, and `AutonomousRegistry.runs_for_job(job_id, owner_user_id)` is the tenant-checked lookup. `pause_autonomous_run` appends an `operator_pause` inbox record; the child stops at its next safe boundary, the acknowledged paused terminal is the public state `paused` (terminal for the process, resumable), and `resume_autonomous_run` starts the successor. `autonomous_run_resumable` is the pause predicate and the run read gains `pausable`. A run the owner cannot pause raises `RunNotPausable` (409) naming cancel, steer or resume.
- `control_plane/runs_helpers.read_owned_autonomous_run(registry, app_state, control_run_id, owner_user_id)` reads a run by its stored owner id with no session, for a reader in the gateway process acting on records it holds under that owner; `read_autonomous_run` delegates to it, and another owner's run is `AutonomousRunNotFound` as a missing one is.
- A skill launch carries an optional `objective`, the launcher's instruction for the run. `AutonomousDispatchRequest.objective` is accepted only with `mode="skill"` (stripped, non-empty, no NUL; 422 otherwise) and flows through `AutonomousRegistry.start(..., objective=None)` to `AutonomousTask.objective` and the task manifest, the signed `AutonomousLaunchWorkload.objective` (omitted when `None`, so every other launch signs the bytes it signed before) and `build_autonomous_cmd(..., objective=)` (`--objective`, argv-budget projected like `--context`). A resumed or approval successor inherits its predecessor's objective.
- A launch may carry tool rules for its run. `AutonomousDispatchRequest.tool_rules` (the control door, and the jobs run owner's skill launch) and `AgentRunScheduleDispatch.tool_rules` (a schedule's dispatch, on create and update) take an optional rules document (`{"version": 1, "rules": [...]}`), parsed at the entry by `tool_availability.parse_tool_rules` and refused with its finding as 422. The schedule stores the document on its dispatch as written (omitted when absent) and parses it again at each fire, failing that fire with the finding if the stored file no longer parses. `AutonomousRegistry.start(..., tool_rules=None)` keeps it on `AutonomousTask.launch_tool_rules` and in the task manifest's `launch_tool_rules` (omitted when absent, so a run without rules writes the row it wrote before); a resumed or approval successor carries its source's rules and refuses rules of its own. Nothing reads the stored rules to decide tools yet, and they are not in the signed launch envelope.
- Each user has tool settings with their own route and store. `GET`/`PUT`/`DELETE /api/control/tool-settings` (`control_plane/tool_settings.py`) read, replace and remove the signed-in tenant's rules document (`{"version": 1, "rules": [...]}`, parsed by `tool_availability.parse_tool_rules`) through the application's store, `GatewayServerConfig.tool_settings_store_for` (a `tool_settings_store.ToolSettingsStore`: `read_tool_settings`, `replace_tool_settings`, `reset_tool_settings`; `accept_tool_settings` and `parse_stored_tool_settings` are the parses a store uses). Without a store every verb answers 503 `tool_settings_store_not_configured`. A stored value that does not parse is `ToolSettingsUnreadable` (409 with `source`, `where`, `problem`, `repair`), never replaced by `PUT` and removed by `DELETE`; a store failure is `ToolSettingsStoreUnavailable` (503). A refused document is 422 `tool_settings_refused` with the parser's `where` and `problem`, so the route takes no approval key. Only a bearer whose `verify_token_caller_kind` is `human` writes (403 `tool_settings_need_your_own_login` for an agent bearer, `tool_settings_login_unrecognised` for an unclassified one, `tool_settings_shared_login` for a shared community login). Nothing else reads the settings yet.
- A run row rehydrate declines is named, not dropped. `AutonomousRegistry.rehydrate` registers no run for a stored row whose manifest it cannot read (31 exits, each a defect of the row's own manifest, such as an earlier version or an invalid authority), and its row stays in the store untouched; the registry now holds each such row as `autonomous_runner_state.DeclinedRun(task_id, control_run_id, owner_user_id, reason)` (`reason` is the text its skip warning logs, `Skipping <reason>: <row>`; the warning text is unchanged) and `AutonomousRegistry.declined_run_for_owner(control_run_id, owner_user_id)` answers it for the recorded owner only (another owner's row, a row naming no owner and an unknown id answer `None`). `control_plane/runs_helpers.read_autonomous_run` and `read_owned_autonomous_run` raise `AutonomousRunUnreadable(control_run_id, reason)`, a subclass of `AutonomousRunNotFound` (the routes still answer 404), for such a row; the plain `AutonomousRunNotFound` stays the answer for an id no row carries. `AutonomousTask.is_owned_by` and `DeclinedRun.is_owned_by` share one ownership rule.
- A run's tool loads are rows beside its run row. `AutonomousRunStore` creates `autonomous_loads` at open (`(control_run_id, load_seq)` key, no method deletes a row), `record_load(control_run_id=, load_seq=, record_json=, recorded_at=)` writes only while the run has a live unquarantined row and refuses a key clash (`False`, never an overwrite), and `loads(control_run_id)` reads `StoredLoad` rows in `load_seq` order. The call-row lane carries two new frames: `load` (`{kind, load_seq, record, recorded_at}`; the owner parses `record` with `LoadRecord.from_json` before writing and drops and logs one that does not parse) and `load_barrier` (`{kind, through_seq, call_seq}`). `CallRowReporter.report_load(record)` numbers loads from its own counter beside `call_seq` and never waits or raises. `CallRowReporter.ensure_loads_recorded()` sends the barrier for the last `load_seq` it assigned and returns `None` when the owner holds every number from 1 to it, else the refusal (also on a failed send or no acknowledgement inside the intent's bound); a run that sent no load returns `None` with no frame. The barrier's acknowledgement is the approval channel's existing call acknowledgement, keyed by a `call_seq` the barrier draws from the reporter's one call counter, so it never resolves a call's waiter and the channel's wire format is unchanged. A delegated approval lifecycle awaits the barrier before it sends the owner its private capture, the owner's first sight of the approval, and a refusal raises there so no approval is shown for a run whose loads are not all recorded. `call_row_lane.loads_for_replay(store, control_run_id, resumed_from_of=)` returns the load records of a run and its predecessors, oldest run first, and raises `LoadReplayRefused` with code `incomplete` (naming the run and the missing numbers) or `unreadable`, never a shorter list.
- A registry run binds one keyed load sink at `agent.autonomous.entry.main` (`registry_tool_load_recorder(reporter)`). The root, every sealed child and every fork have independent `McpActivationFold` state; their adapters forward `(party_key, LoadRecord)` to that sink before each committed effect, and the sink stores the row with that party (`reporter.report_load(record, party=party_key)`).
- A run's load rows name the party that loaded (A38 D7, `docs/design/a38-load-events-rows-2026-11-11.md`). **Breaking for callers of the load seam:**
  - `CallRowReporter.report_load(record, *, party)` takes a required `party` (a string of 1 to 256 characters: `"root"`, or a sub-agent or fork's physical task id). An invalid party raises before a `load_seq` is drawn.
  - The `load` frame is `{kind, load_seq, party, record, recorded_at}`. The owner drops and logs a frame without a valid party, leaving a gap the barrier and the replay refuse.
  - `AutonomousRunStore.record_load(..., party=...)` requires it, and `StoredLoad.party` is `str | None`. A store made before this gains a nullable `party` column at open, and its earlier rows keep NULL.
  - `call_row_lane.loads_for_replay` returns `PartyLoad(control_run_id, load_seq, party, record)` rows, not bare records. It refuses a chain holding a NULL-party row as `unattributed` (`LOAD_REPLAY_UNATTRIBUTED`), naming the run and its numbers.
  - `CallRowReporter.last_load_seq()` returns the last number assigned, or 0, under the load lock. `CallRowReporter.report_load` returns the `load_seq` it sent, or `None` when the clock or the send failed after the number was drawn.
  - The launch envelope's `activation_load_records` is a list of `{party, control_run_id, load_seq, record}` elements, one per replayed row in envelope order (run chain, oldest run first): exactly those four keys, a party of 1 to 256 characters, a canonical run id, a positive integer `load_seq` and a record `LoadRecord.from_json` parses. Signing and decoding refuse any other element. The resumed child's root fold replays the `"root"` rows; `GatewaySession.autonomous_load_rows` is the run's one shared append-only list of `PartyLoad` rows: the envelope's, then each load the run reports (`registry_tool_load_recorder(reporter, load_rows, control_run_id)` appends it with the `load_seq` `report_load` returned, and nothing when that is `None`).
  - `registry_party_loads_for_replay(records, party_keys)` takes `PartyLoad` rows and returns those whose party is in a sealed child's lineage task ids, in envelope order; a sibling's and the root's rows never reach the child's fold.
  - A learning fork records its launch cut point. `spawn_learning_fork` puts `ForkLoadCut(control_run_id, last_load_seq(), parent_party_keys)` (each key passes `require_load_party`) in the fork's registration metadata (`fork_load_cut`), which its own journal carries. `GatewaySession` gains `autonomous_control_run_id` (the run's own id, set at child admission) and `autonomous_load_party_keys` (`("root",)` for the root, a registry child's lineage task ids, `None` for a learning fork's snapshot: such a session names no cut). `registry_fork_loads_for_replay(rows, party_key, stored_cut, run_chain)` builds a cold-rebuilt fork's records: its parent's lineage rows up to and including the cut (an earlier run's, or the cut's run through its `load_seq`), plus the fork's own, in envelope order. It refuses with `RegistryPartyLoadReplayRefused` (`code="fork_load_cut_unavailable"`) when no cut was recorded (a fork launched before this), when the stored cut does not parse, and when the cut's run is not in the run's chain, or a parent-lineage row's run is not. The chain is `GatewaySession.autonomous_run_chain` (the runs it resumed from, oldest first, then itself), never derived from the rows, so a run that loaded nothing still has its place. The launch envelope carries the predecessors as `activation_run_chain` (a list of distinct canonical run ids, omitted for a first run; signed and decoded by the one validator) and `autonomous_runner_start.run_chain_of` walks it.
  - Numbering and the approval-park barrier stay run-wide. Each party's fold reports its own party through `registry_tool_load_recorder`: `"root"`, or a sub-agent or fork's physical task id.

### Changed

- Learning forks and native workflow nodes ask the same composed tool-availability owner as `run_agent`; admission records its answer and narrows tools within the parent's available set. Fork setup now requires the session's answerer and parent answer.

- Forks keep at most their parent's last advertised tools, narrowed by the tool-availability owner's answer, and an independent launch snapshot of its load fold. Their dispatcher refuses `load_tools` and uses a fixed call gate; later parent loads and unloads cannot change the fork.
- Sealed children load through their party's fold, with no second load ledger. Availability folds load records; definitions always come from the sealed snapshot, preserving hosted-confined projections.
- `run_agent` construction requires an application-supplied `ToolAnswerer` and explicit `agent_type`, including convenience and YAML entries; missing inputs raise `ToolAnswererRequired` or `AgentTypeRequired`. YAML projects declare `tool_answerer: module:callable`, a zero-argument example/application-owned factory used by `agent run` and `create_app_from_env`; explicit Python injection takes precedence. Examples 10 and 11 declare their own factories. Library entries never import product authority.
- Child admission freezes the parent's provider definitions once, using that same snapshot for the availability question and admitted schemas.
- A hosted takeover holding a handed write fence commits an earlier-epoch run's owed terminal record as `successor`, without consulting the old disk's lease or probing its group. The row stores `terminal_writer_epoch`, `terminal_basis: fenced_by_epoch` and `predecessor_bound`; the receipt follows the write, and restarts retain these facts without another commit. The fence closes only the journal: children and obligations stay unknown until the stored bound is shown past on the edge's own clock (next bullet), then read `past_lifetime_bound` / `ended_with_runner` on `instance_lifetime_bound`; the successor states no detach. Same-host observation and old rows are unchanged.
- A successor's stored lifetime bound clears children and obligations only on the edge's own clock. `completion_reads.EdgeClock(edge_sent_at, edge_sent_maxerror_s, received_monotonic, boot_id, session_id)` is the edge's bootstrap send stamp with the runtime's monotonic receipt; `read_edge_clock(path)` reads the adapter's `edge-clock.json` (None when absent, None with one warning when malformed; never raises), `handed_epoch_from_environment` reads it beside the bundle into `HandedEpochFacts.edge_clock`, and the successor's terminal record stores it as `edge_clock` beside `predecessor_bound` (older rows load with None). `LifetimeBound` gains `instance_seen_maxerror_s` (from `PredecessorInstance`; None on older rows), and `passes_at` is now `instance_seen_at + lifetime_cap_seconds + INSTANCE_TERMINATION_WINDOW_SECONDS`, the moment on the edge's clock before error terms: `EDGE_CLOCK_STEP_ALLOWANCE_SECONDS` is deleted. The read clears only when the bound has an `instance_seen_maxerror_s`, an `EdgeClock` is stored, the stored `session_id` is present and equals this instance's `HANK_RUNTIME_SESSION_ID` (`runtime_placement.RUNTIME_SESSION_ID_ENV`), this host's `/proc/sys/kernel/random/boot_id` is readable and equals the stored `boot_id`, and `edge_sent_at + (time.monotonic() - received_monotonic) - edge_sent_maxerror_s >= instance_seen_at + instance_seen_maxerror_s + lifetime_cap_seconds + INSTANCE_TERMINATION_WINDOW_SECONDS`; this host's wall clock is never read. Otherwise children and obligations stay unknown, as before.
- BREAKING: the reaper probes the recorded process group of a run whose leader it reaped without confirming a group kill, and records the answer. `completion_reads.ProcessReap` is `schema_version` 3 with `group_observation: "observed_empty" | None`. When `process_reaped` and not `group_kill_confirmed` (the child exited by itself, or the kill found the group already gone, either of which may leave descendants), `AutonomousRegistry`'s reaper runs `_observe_recorded_group` (the same bounded probe as a restart's: signal 0, `_GROUP_REPROBE_TRIES` tries) and stores `observed_empty` only when it answers "no such process"; a confirmed kill makes no probe, and a group that is alive, one the probe may not signal, a failed probe or no recorded group stores `None` (the probe's `observed_reboot` is not this reap's observation and is stored as `None`; a live reap of a child this process spawned cannot meet it). `_workflow_completion_facts` accepts `process_reaped and (group_kill_confirmed or group_observation == "observed_empty") and terminal_manifest_committed` and rests the facts on `observed_kill` when the kill was confirmed and `observed_empty` otherwise; calls are read from the call rows as before and the probe decides no call's outcome. `observed_empty` speaks for the child's recorded process group only: processes the child starts in their own groups (`run_bash`'s shell, the read-only file tools' worker) are ended by their lifeline watcher when the child dies, promptly but not synchronously with the reap, not by this probe. `parse_stored_process_reap` loads a stored schema-2 (and schema-1) reap with `group_observation` None, so no stored run changes meaning. Rollout: a gateway revision before schema 3 that reads a manifest holding a schema-3 reap refuses it as an unknown schema (`parse_stored_process_reap` there validates any reap that is not schema 1 against `ProcessReap` with `schema_version: Literal[2]` and raises `ValidationError`); rehydrate declines the row (`DeclinedRun`, reason `autonomous manifest with invalid process_reap`) and registers no run for it, so a read of that run answers `AutonomousRunUnreadable` (it fails closed); it never reads the reap as schema 2.
- BREAKING: a resume's admission follows the resumed run's writer epoch (`AutonomousRegistry._require_resume_admission`, replacing `_require_released_owner_lease`; a vote's continuation reaches it through `continue_approval` -> `start(resumed_from=)`). A current-epoch run (none handed and none stamped, or stamped with the handed epoch), or an earlier-epoch run with no fence handed, needs its owner lease released (a held lease refuses before any probe). If it recorded a process group, `_observe_recorded_group` must also observe it gone (`observed_reboot` or `observed_empty`); a group that answers alive or one the probe may not signal is refused (`RuntimeError`, as before). A run that recorded neither `process_group_id` nor `process_group_pid` (rows written before the group was persisted, or a run that never spawned) is admitted on the released lease alone, as before; one that recorded only one of the two is refused as inconsistent. An earlier-epoch run with the fence handed is admitted on the handed fact; its lease file is not consulted. A run stamped after the handed epoch, or one of the two absent, is refused with `ResumeEpochIntegrityFault` (`resume_epoch_integrity_fault`, HTTP 500) whose `next_call` is `GET /control/runs/<id>`.
- BREAKING: the rehydrating owner writes a run's terminal record only on an observation, and every terminal commit names its writer. At a restart that finds a run active with its owner lease released, `AutonomousRegistry` no longer rewrites it `interrupted` by default: it observes the run's recorded process group (`_observe_recorded_group`) and commits the record only when the recorded `host_boot_id` is not this host's boot (basis `observed_reboot`, no probe) or a probe that sends nothing (`os.killpg(group, 0)`, tried `_GROUP_REPROBE_TRIES` times `_GROUP_REPROBE_INTERVAL_SEC` apart) answers "no such process" (`observed_empty`). A group that is alive, one the probe may not signal, a failed probe, or no recorded group writes no record: the run reads `interrupted` with `facts.receipt.state == "missing"` and every other fact `unknown`/`none`, its row is left as written, and a later restart observes again. The run's facts rest on the observation (`AutonomousTask.group_observation`: journal `closed`, obligations `ended_with_runner`, detach `ended_by_reap`; children `none_live` on `observed_reboot` and `unknown` on `observed_empty`, which holds no call list). `AutonomousTask.terminal_writer` (`completion_reads.TerminalWriter`: `owner_reap` for every commit the live owner makes, `owner_rehydrate` for the rehydrating owner's, including a run its child's terminal events settle and a parked run whose approval was cancelled) and `group_observation` are stored in the run's manifest (`terminal_writer`, `group_observation`; a value off the two literal sets declines the row) and `ReceiptFact.written_by` reads the stored writer, so no new commit reads `not_named`; a record written before commits named their writer still names the reaper only where it holds the reap. A row an earlier rehydrate rewrote `interrupted` (no writer, no reap, the rehydration error) loads as no terminal record, so a second restart no longer reads the receipt as committed with no new fact. Callers of `read_workflow_completion` with their own record object must carry `terminal_writer` and `group_observation`.
  - A terminal record's receipt follows its write. Rehydrating a run whose own terminal events settled it, and reconciling a continuation whose approval was denied as `run_cancelled`, now read `terminal_manifest_committed` and `terminal_writer` from the write's result: when `_write_task_manifest` writes no row, the run keeps its observed state, reads `missing` with no writer, and logs a warning that its terminal record was not written. Before, both sites ignored the result and the receipt said `recorded` / `owner_rehydrate` for a row never written.
  - A row an earlier rehydrate rewrote `interrupted` (no writer, no reap, the rehydration error) still owes its record: the next restart checks its owner lease and observes it as it does a row found active, committing it as `owner_rehydrate` on an observation and writing nothing otherwise.
- One sealed `load_tools` for every sealed child. `sealed_tool_loads.make_sealed_load_tools_handler(sealed, on_loaded=None)` is bound by an autonomous run and by an in-process `run_agent` child alike (`ToolLoadNotRecorded` moved there; `sub_agent_tool_loads.make_sealed_load_tools_handler` and `agent.autonomous.runtime_sealed_tools.make_sealed_load_tools_handler` are deleted). A `run_agent` child's load now carries `_load_servers`/`_load_local_tools`, so its runner re-advertises its tools array after a load, and an empty or non-string `servers` entry is refused (`invalid_input`) instead of dropped.
- `AutonomousTask.launch_tool_answer` is a `ToolAnswer`, parsed once where the manifest is read (`tool_availability.parse_tool_answer_record`, refusing with `ToolAnswerRecordError`; a manifest whose stored answer does not parse is not rehydrated) and written with `tool_availability.tool_answer_record`, which moved there from `admission` and now takes only an answer.
- `AutonomousTask.session_log_authority` is removed; nothing read it since the reap reads call rows; stored rows carrying the key load unchanged.
- `/api/control/batches/{id}` detail and cancellation responses expose per-child `child_outcomes` with canonical job/run identities; cancellation replays retain the same keyed-only child list. `POST /api/control/batches/{id}/retry-failed` carries `prior_batch_id` and, when needed, `excluded_children`. `BatchRegistry.retry_seed_for_batch` restores unchanged completed and gated siblings from the source batch's recorded stage outcomes and `stage_refs`, without re-execution, new run/JobStore rows or spend; preserved STOP gates still prune same-track and cross-track dependents, and required context survives chained retries. Choose-route upstreams are honestly classified `retried` with `route_input_required` when that ticker has retryable work. `excluded_children` skips blocked, active and `per_child_cancel` siblings and their dependents. Retired `preserved_completed_children` and `retry_child_keys` spec keys are refused. Coverage: `tests/api/agent/batch/test_registry.py::test_retry_seed_for_batch_preserves_recorded_stages_and_refs`, `::test_retry_seed_for_batch_retries_choose_route_inputs`, `tests/agent/test_control_batches.py::test_control_batches_retry_failed_selects_exact_child_on_shared_ticker`, `::test_control_batches_retry_failed_includes_routing_skip_with_keyed_failure` and `tests/api/agent/batch/test_controller.py::test_prior_batch_retry_preserves_stages_and_context`.
- Cancellation (first DELETE and its replay) and `failures` render one `BatchRegistry` child-outcome record: a child whose stage failed while a cancel request stands keeps its real status, error and spend, with `cancel_requested` as its own fact; non-retried sibling placeholders never appear; `failures` is the `retried` outcomes, not a second predicate. A blocked child's `retry_reason` is its recorded error, absent when none.
- BREAKING: no approval-store read finds an ask by the provider's tool call id. `ApprovalRequestStore.get_by_tool_call_id`, which returned the newest row with that id (across every user when no `owner_user_id` was given, as the raw-patch resolver called it), is deleted from the store, `ApprovalRequestStore`, `ApprovalRemoteClient`, `BoundApprovalRemoteClient`, `RemoteApprovalRequestStore` and the autonomous acknowledgement store protocol, with its operation `request.get_by_tool_call`. A run reads its own ask with `get_for_run(approval_id, *, owner_user_id, request_id)` (operation `request.get_for_run`): the row of the approval id the run recorded, or `None` for any other user's or run's row under that id. The reaper's read of a reaped run's unresolved call (`AutonomousRegistry._call_approval`) uses it, so run A's interrupted call is never answered from run B's row with the same `call_0`. The raw-patch reference names the ask it was minted for: `raw_patch_authorization_store.encode_reference(approval_id)` mints `approval-ref:v2:<approval_id>`, and `decode_reference` refuses a `v1` reference (which named the tool call id) or a bare approval id as malformed. `RegisteredMcpPlannedToolCall.materialize_authorized_input` takes the approval id, and the dispatcher and the SDK runner pass the approved row's. `resolve_raw_patch_authorization_reference(reference, *, owner_user_id)` resolves only that owner's row; the research route `POST /files/{id}/patch-ops/apply` passes its trusted user, so one run's apply can neither consume another run's approval nor be refused because of another run's newer row. An operation's name is now its contract: `request.create_or_get` is renamed `request.create_or_get_by_approval_id` and `raw_patch.resolve` is renamed `raw_patch.resolve_for_owner`, so a keeper older than this refuses them as unknown operations (`malformed_envelope`) instead of running its own older method under the old name; a test checks every operation against the recorded tables of earlier keepers. `STORE_METHOD_DISPATCH_COUNT` stays 67. Rollout: the keeper first; a runtime meeting an older keeper now fails closed on these operations.
- BREAKING: an approval ask the parent delivers for a child is found by its own approval id, never by the provider's tool call id. `ApprovalRequestStore.create_or_get_by_tool_call_id` is replaced by `create_or_get_by_approval_id(request) -> (request, created)`. It writes the ask once, and a redelivery of the same ask returns the row stored under that approval id. A stored row whose `user_id`, `request_id`, `run_id`, `session_id`, `tool_call_id`, `tool_name`, `args_hash`, approval constraint, required owner or reuse fields differ is refused with a `ValueError` naming the fields, and is never handed to the request. The remote operation `request.create_or_get` now dispatches to that method. `create_or_get_with_prepared_business_model_change` finds an existing ask only within the request's own user, request, run and session, and an empty tool call id matches nothing (Anthropic turns a missing block id into `""`, which repeats too). Before this, both looked an ask up by tool call id alone, across every user and run. A provider that sends no id gets one made from the call's place in its turn (Ollama `call_{index}`, Google `fc-{index}`), so a second ask was handed an earlier ask's row. `create_delegated_autonomous_approval` then bound the new call's operands under the earlier approval, and when both asks were in one run an approved earlier ask continued the new call with its own operands. Rollout: the keeper first. A keeper older than this still matches by tool call id.
- BREAKING: the run store's two readers for other processes, `read_stored_runs_live` and `read_stored_runs_snapshot`, are replaced by one, `read_stored_runs(path) -> StoredRunsRead` (`rows: list[StoredRun]`, `read: "copy" | "in_place"`); no alias remains and no caller chooses a reader. A store with no WAL frame and no rollback journal (three observations, two identical reads of the main file) is answered from a copy of its main file and nothing in its directory is touched; any other store is read by SQLite in place (read-only open and backup), which may create `-shm` or an empty `-wal` beside it, and a `-wal` or journal is never copied or interpreted. Absent and unreadable stores keep `AutonomousRunStoreAbsentError` and `AutonomousRunStoreUnavailableError`; the caller holds no connection to the store. The throughput report's `autonomous_runs` source row carries `"read": "copy" | "in_place"`. Design: `docs/design/run-store-one-reader-2026-11-11.md`.
- `CANCEL-STOPS-THE-RUN-FIRST-2026-11-11`: `cancel_autonomous_run` cancels the run first, closes pending asks through `AutonomousRegistry.close_pending_approvals_for_cancel`, and returns `pending_approvals_close` so callers can distinguish stopped runs from asks not yet closed. In-process, `cancel` closes a non-completed run's pending asks as `run_cancelled`, retaining that intent across in-process retries; if the gateway restarts before an uncancelled dead run's ask close succeeds, startup closes leftover asks as `run_ended`. A `completed` run keeps `run_ended`. Startup parked-approval reconciliation transitions only `awaiting_approval` runs rather than rewriting terminal non-cancelled runs. Persisting `cancellation_requested` in manifests aligns post-restart rehydration (`awaiting_approval` -> `killed`) and persistent-grant fencing with in-process behaviour; older manifests default to `False`, and older readers ignore the key. Persistent-grant fencing follows the recorded cancelled state, including a persisted cancellation request, never fencing a completed or uncancelled failed run.
- An approval request's class is the effect its tool's registration declares: `approval_policy.ToolClass` is `agent_workflow_contracts.tool_registration.ToolEffect`, not a second list. The list it replaces lacked `support` and `preview`, so the remote approval store (a per-user runtime's store at the edge) refused a request of either class as a malformed payload while the local store kept it; a registered `preview` tool that asked under `ask_all` could not record its ask there. `STANDING_APPROVED_TOOL_CLASSES` gains both. Rollout: the keeper first. A keeper that predates this still refuses the two classes, as before.
- `ToolErrorType` gains `not_permitted`. `classify_tool_error_type` returns it for refused-authority codes (`role_policy_denied`, `approval_denied`, `user_denied`, `operation_unavailable`, `skill_not_allowed`), which it returned as `confirmation_required`, and for an owner that declares `not_permitted`; `confirmation_required` now names only a refusal that a re-run with its confirmation answers. The model-facing `error.type` of those refusals changes accordingly.
- A vote on the pending ask of an autonomous run that has ended records no vote. `POST /chat/tool-approval` and `POST /control/runs/{run_id}/approvals/{approval_id}` have the registry's ended-run close run (`AutonomousRegistry.close_pending_approvals_of_ended_run`, a door's entry to the existing close; `control_plane.autonomous_approval_delivery.answer_vote_on_ask_of_ended_run` is the one function both doors call before they record anything) and answer from the row it leaves: 200 with the stored denial (`approval.decision_reason` `run_ended` or `run_cancelled`), `outcome: "already_decided"` for a deny and `"conflict"` for an approve, `state_unchanged: true`, no `continuation` and no delivery. If the close could not close the row the door answers 503 and the ask stays pending; a later vote runs the close again. A run that has neither ended nor takes decisions answers 409 `Autonomous run is not running` at both doors. Before this a vote on such a row was recorded at the chat door and at the control door's parked route (the row read approved or denied by the voter and the continuation hooks ran), and the control door answered 409 only for an ask with no captured call. A run that takes decisions, a run parked on its ask included, is unchanged.
- BREAKING: a registration with approval mode `always` is its owner's alone. A bound host policy module must now provide `get_tool_registration_approval_mode(tool_name, *, runtime_server=None) -> str | None`, which answers the registered approval mode for any local or MCP tool it knows and `None` for a name no registration owns (`resolve_approval_constraint` reads it; a module without it fails at the first approval decision). `run_approval_lifecycle` and `ToolDispatcher._run_approval_lifecycle` no longer take `required_owner_user_id`: they set it to the run context's `user_id` when `approval_constraint` is `fresh_human_owner`. Every producer of an approval request reads the mode (`single_user_policy.approval_constraint_for_mode`, or by name `resolve_approval_constraint`) and builds the request `fresh_human_owner`. The invariant is enforced in `approval_policy.py`: `approval_reuse_fields` gives such a request reuse mode `disabled` and no key whatever its producer computed (`build_approval_request` applies it, as do the resumed-request comparison, the Agent SDK path and the parent's delegated write); `constrain_approval_decision` takes the grant, scope hint, grant reference and predicate from its decision and turns an `auto_approve` outcome into `request_user_approval`; `approval_reuse_scope_authorized` is false for it; `approval_constraint_permits_grant_or_reuse` is the one predicate the vote door, the lifecycle and the store ask before a grant is minted or reused. It asks under every setting and is executable only on the vote of the user the run acts for. On `ParentDelegatedApprovalRoute` the parent reads the constraint from its own registration of the request's policy name and the owner from the run record, whatever the child projected. No product tool registers `always` yet.
- BREAKING: `approval_policy` is each user's own setting, kept in the approval store; nothing reads it from the operator file.
  - The row. `SQLiteApprovalStore` creates table `approval_policy_settings` (one row per `tenant_storage_id`: `approval_policy` `approve_all`|`ask_all`, `set_at`, `set_by` (the setter's owner user id), `set_by_caller_kind`, `set_from_channel`, `version`). A tenant with no row reads the packaged default, `approval_policy.DEFAULT_APPROVAL_POLICY` (`approve_all`); nothing is copied from an operator file. `approval_policy.ApprovalPolicyMode` (moved from `run_settings`), `parse_approval_policy_mode` and `ApprovalPolicySetting` (`is_default` is `version == 0`) are the approval owner's.
  - The port. `ApprovalRequestStore.get_approval_policy(*, tenant_storage_id) -> ApprovalPolicySetting` and `set_approval_policy(*, tenant_storage_id, approval_policy, decider_id, caller_kind, channel: str | None) -> ApprovalPolicySetting`. The setting is the user's whatever channel they set it from: `channel` is a fact of the write, stored NULL (`set_from_channel` `None`) when the setter's session has none, as an unpinned login's and the CLI's do; a blank one is refused. A table made while `set_from_channel` was `NOT NULL` is rebuilt once at open, every row kept. The write refuses any caller kind but `human` (`ValueError`, 409 on the wire) and blank ids, advances `version`, commits, then writes an `approval_policy_set` approval audit entry (`ApprovalAuditEmitter.emit_approval_policy_set`, a `state_write` pre-execution record under the same write rule as a vote's record: the row is committed first, and a failed audit write raises to the setter). They are store methods 69 and 70 of the approval remote contract: operations `setting.approval_policy_get` and `setting.approval_policy_set`, both tenant-checked on `tenant_storage_id` (`CREATION_OWNER_FIELDS`), carried by `BoundApprovalRemoteClient` and `RemoteApprovalRequestStore`; `STORE_METHOD_DISPATCH_COUNT` is 70 (the cancel pair's store method came first). A keeper older than this revision does not know the two operations and answers them `400 malformed_envelope`; a runtime against it refuses its turns at entry. The keeper takes this change first.
  - Binding. `single_user_policy.current_approval_settings()` returns what the current entry bound and raises `ApprovalSettingsUnbound` when nothing is bound; it no longer reads `load_run_settings()`. `pin_approval_settings(settings)` requires a value. `tenant_approval_settings(store, tenant_storage_id, *, entry)` reads the row once at an entry and raises the store's error, or `ApprovalSettingsUnbound` when the entry reaches no store. Every interactive entry binds its tenant's row: a chat turn (`server_chat_helpers._dispatch_chat_turn`, both the chat door and a control chat run), a direct turn (`direct_turn.open_direct_turn`, the tool door), and an approval continuation (`ApprovalContinuationOwner.continue_decided_approval`, for the request's tenant). A store that cannot answer refuses the entry before any model call.
  - Launches copy the launching tenant's row. A launch with no turn around it binds through one function, `single_user_policy.launching_for_owner(store, owner_user_id, *, entry)`, over the gateway's approval store: `control_plane/runs_helpers.dispatch_autonomous_run` and `resume_autonomous_run` (which the jobs run owner calls) and `control_plane/batches.dispatch_batch_in_process` read `app_state.gateway_approval_store`; a schedule fire reads the store `AgentRunScheduleRunner` is now given (`approval_store`, a required keyword; the gateway passes `gateway_approval_store`). `AutonomousRegistry.start` and `BatchRegistry.acquire_batch` store that copy as before. A stored run keeps its stored record. `run_autonomous` keeps an enclosing binding; called on its own it binds its session tenant's row from the ledger its route records into, or, when the route reaches no ledger, the packaged default.
  - Setting it. `GET {prefix}/approval-policy` answers `{approval_policy, is_default, set_at, set_from_channel}` for the bearer's tenant to any authenticated session; `PUT {prefix}/approval-policy` with `{"approval_policy": mode}` admits a human caller only (403 `approval_requires_human_caller` / `caller_kind_unresolved`, nothing written), writes the row and answers the same shape; an unknown mode is 422. `approvals.require_human_caller` takes the refusal wording as keyword arguments.
  - Run settings lose the key: `RunSettings.approval_policy`, the defaults-file key and the approval branch of the reader go. An operator file that still carries `approval_policy` has it ignored with the unknown-key warning. `set_operator_setting` applies the reader's rule to unknown keys already in the file: it warns, validates only known keys, and writes those keys back as it found them, so a file holding a deleted key (`approval_policy`, `approve_live_orders`) can still be written; `set_operator_setting("approval_policy", ...)` is refused as an unknown setting and leaves the file unchanged.
  - Consequence: a gateway whose operator file said `ask_all` starts every user at `approve_all`; each user who wants to be asked sets it.
- BREAKING: the `approve_live_orders` setting is deleted. A live order and a cancel (the `irreversible` class) ask a human under every setting, `approve_all` and `ask_all` alike; `approval_requires_human` returns `True` for that class and `SingleUserApprovalPolicy.policy_version` is `6`. `ApprovalSettings` and `RunSettings` lose the field, and `run_settings.defaults.json` loses the key, so a stored approval record is exactly `{approval_policy}`. `ApprovalSettings.from_record` refuses a record that still carries `approve_live_orders`. An operator file that still carries the key has it ignored with the existing unknown-key warning; `set_operator_setting("approve_live_orders", ...)` and `pinned_run_settings(approve_live_orders=...)` refuse it as an unknown setting.
  - Stored copies are migrated where they are kept. The batch registry drops the key from its `launch_approval_settings_json` column when the store opens. The autonomous run store drops it from `launch_approval_settings` in every row's payload, quarantined rows included (`autonomous_run_store`, the payload migration `drop_approve_live_orders`): at every store open, and inside the manifest import over the rows it inserts. Both are idempotent; a null setting stays null. The run store's readers for other processes (`read_stored_runs_live`, `read_stored_runs_snapshot`) read a copy and do not migrate.
  - There is no reverse migration. A revision before this one, started on a migrated store, meets records without the key and its exact reader refuses them: such a run cannot resume there and a batch's pin cannot be read.
  - The policy version change is a new policy generation. A parked ask made under the earlier version is re-issued for a decision under the current policy at its first vote, as after any change of the policy version (`approvals.py`, the generation check before a parked vote): that vote is answered `policy_generation_changed` and the person decides the re-issued ask.
- BREAKING: `CompletionRead.facts` carries the run owner's completion facts, each with the basis it rests on (`completion_reads.CompletionFacts`: `JournalFact`, `ReceiptFact`, `ChildrenFact`, `ObligationsFact`, `DetachFact`, and `LifetimeBound`; strict and frozen, and each refuses a state its basis cannot support). The field is required: a workflow read always carries facts and a chat or runner read always carries `None`, so every caller that builds a `CompletionRead` must pass it. The serialized read gains `facts`. `read_workflow_completion` works out the facts first and renders its existing fields from them, so those fields are unchanged; the reaper's confirmed reap of a committed run is basis `observed_kill`. A committed receipt names `owner_reap` as its writer only when the record holds the reaper's `ProcessReap`; any other committed record reads `not_named`. `read_runner_completion`'s `source` is `"chat"` or `"runner"`.
- BREAKING: `AgentSDKRunner` passes `ClaudeAgentOptions(tools=sorted(admitted_sdk_builtin_tools(channel)))` (`--tools ""` off `SDK_WEB_TOOL_CHANNELS`, `--tools WebFetch,WebSearch` on `SDK_WEB_TOOL_CHANNELS`) instead of leaving CLI built-in admission solely to `disallowed_tools`, and `sdk_runner_approval.can_use_tool_callback` fails closed with `sdk_builtin_denied` on non-admitted CLI built-ins (`Bash`, `Write`, `Edit`, `NotebookEdit`, `Read`, `Glob`, `Grep`, and unreviewed CLI built-ins) and `role_policy_denied` on session-authority-denied `mcp__` tools.
- BREAKING: a run owner's child reports each tool call before it dispatches, and the owner's reap reads those calls as rows. The child's one reporter (`call_row_lane.CallRowReporter`, built in `api/agent/autonomous/entry.py`, held on `GatewaySession.autonomous_call_row_reporter` and handed to the root runner, every sub-agent runner and every fork runner through `AgentRunner.bind_call_row_reporter`; a runner outside a run owner's child has none and is unchanged) gives each call about to dispatch a `call_seq` from its own counter and sends `call_intent` up the event channel's private lane (outside the terminal count and digest, and never a run event); a read-only call (the risk owner's `get_tool_risk_value`) never waits, and any other call is dispatched only after the owner's acknowledgement that its row is recorded. A call that is refused, unacknowledged inside 10 seconds, unsent, or made by a child with no approval channel is not dispatched: its result carries the error code `call_intent_not_recorded` (a policy-class refusal in `tool_dispatch_classification`; the message says the call was not dispatched and may be made again) and its row, if one was written, closes `not_dispatched`. The reporter also sends `call_outcome` for a call whose exit observed something (`completed` once an attempt returned, `not_dispatched` when the call never dispatched; a call still in flight sends none) and `call_parked` (the approval's own id) when a call parks on an approval; neither waits or fails the call. A call the runner refuses before dispatch (preparation failed, tool excluded) is not reported and keeps its own error. The owner writes the rows in `autonomous_calls` (`AutonomousRunStore.record_call_intent`, `record_call_outcome`, `record_call_parked`, `unresolved_calls`; `StoredCall`), keyed `(control_run_id, call_seq)` because a provider's tool call id repeats across turns; the table is created when a store is opened, `SCHEMA_VERSION` stays 1, an earlier revision opening such a store ignores it, and call rows outlive the deletion or quarantine of their run row. The acknowledgement is a second frame kind on the approval channel (`AutonomousCallAcknowledgement`, sent by `AutonomousApprovalChannelParent.send_call_acknowledgement(ack, *, timeout_seconds)` under the run's decision lock, 2 s bound), decoded and authority-checked by `AutonomousApprovalChannelChild.receive`'s one reader and handed to `bind_acknowledgement_handler`'s handler; the decision frame's decode, field set and sequence rules are unchanged, and an acknowledgement is never admitted as a decision and is never written to the approval ledger. `completion_reads.read_unresolved_calls(store, control_run_id, approval_of)` reads a run's rows with no outcome (`approval_of` takes the stored call: a row that names an approval is answered from that approval row by its id, and a row that names none reads `not_gated`; the lookup by tool call id is gone); `unreadable` now means the store could not be read, and the session-log reader of unresolved calls is removed (`calls_unclassified` stays in the literal only because stored reaps carry it). A reader of a reaped run sees `process_reap.unresolved_calls` and `unknown_calls` from rows, and a child whose registry has no approval store (a hand-built registry) refuses calls that can have an effect.
- A run owner's child closes a call's row with what it observed at the call's exit. A side-effecting call cancelled or crashed while its dispatch was awaiting reports no outcome, so its row stays open and the reap lists it unresolved (its external outcome was never seen); a call whose dispatch never began (an exception or cancel between the owner's acknowledgement and the dispatch, or an approved call whose admission failed) closes `not_dispatched`; a call whose dispatch returned, tool errors and exhausted retries included, closes `completed`, as before. `AgentRunner._report_call_completed` is replaced by `_report_call_closed(report, *, in_flight, began)`.
- BREAKING: autonomous run records are rows, not `bg_N.task.json` files. `AutonomousRegistry` keeps each run's manifest (the same `_manifest_payload` object) as one row of `autonomous_runs` in a SQLite database, `autonomous_run_store.AutonomousRunStore`, at `artifact_paths.autonomous_run_store_path(log_dir)`. For a process that is not placed that is `autonomous-runs.sqlite3` in the registry's log directory, and `HANK_AUTONOMOUS_RUNS_DB_PATH` is not read. For a placed runtime (`HANK_USER_STORAGE_ID` set) it is the file `HANK_AUTONOMOUS_RUNS_DB_PATH` names, which must be set and resolve to exactly the desk path the placement registered; otherwise `PlacedRunStoreLocationError` is raised and the registry is not constructed. The store runs in WAL mode, `synchronous = FULL`. A run's first write is an INSERT that refuses a task or control run id already stored. Rehydrate reads the rows, and the next `bg_N` comes after every stored row. Events, logs, spill directories and owner leases stay files in the log directory. The run read (`AutonomousRunRecordPaths`) and the status payload no longer carry `record_paths.task_manifest`. `read_stored_runs_live(path)` reads the rows of a store a gateway may be writing; `read_stored_runs_snapshot(path)` reads a retained root's rows from a private copy and writes nothing in the root.
  - Manifest files of earlier revisions are imported, not read. When a registry opens a log directory it turns the current-version `bg_N.task.json` files into rows and renames each `bg_N.task.json.imported`. The import's marker (a reader raises `AutonomousRunStoreImportPendingError` without it) commits only when every file was decided from bytes that were read: it became a row, a row already held the same run, or its content is not a current-version run record (`ManifestFileImport.refused`; such a file stays where it is). A file that could not be read, or whose task or control run id a different run holds, is named in `ManifestFileImport.undecided`: the registry starts without that run, keeps the result on `AutonomousRegistry.manifest_file_import`, and imports again at its next construction. After the marker nothing reads a manifest file, and there is no downgrade: a revision before this one, started on the same log directory, names none of the imported runs.
  - `session_archive` writes each archived run's manifest from its row. Manifest files still in a run directory are named in a warning (their count and the first five) and not archived.
  - An interrupted run whose owner lease file is absent, or is another file, is no longer dropped at rehydrate. It reads `interrupted` with `_REHYDRATION_OWNER_LEASE_ABSENT_ERROR`, its row is left as written, and resume still refuses on the lease.
  - The manifest records the owned process group (`process_group_id`, `process_group_pid`) and the host boot it was claimed in (`host_boot_id`). Each is null until the spawn.
  - The legacy skill-admission migration is removed: a row without `skill_resume_allowed` or `admitted_skill_execution_limits` is skipped.
  - What holds the import's marker back, and for how long. A file that could not be read is decided at the next construction that can read it. A file whose task or control run id a different run holds is not decided by a later start while that run's row stays (the row goes only when the owner removes it, which it does for a run whose terminal outcome it could not persist); until then it holds the marker back and every reader outside the gateway refuses the store. Taking the file out of the directory does not lift that by itself: the marker commits at the next construction of a registry on that directory, which runs the import again. Files refused by content stay in the directory for good and do not hold the marker back.
  - `read_stored_runs_live` and `read_stored_runs_snapshot` raise `AutonomousRunStoreAbsentError`, a new subclass of `AutonomousRunStoreUnavailableError`, when no file is at the store's path, and `AutonomousRunStoreUnavailableError` when the path cannot be examined or is not a regular file; a store inside a directory the process could not enter used to raise a bare `PermissionError`.
  - A row's key is refused before any SQL (`ValueError`) unless its task id is the canonical `bg_N` of its own number, its control run id holds no NUL, and its payload holds no NaN or infinity; a manifest file with such content is named in `ManifestFileImport.refused`. `AutonomousRunStore.holds_control_run_id(control_run_id)` answers for any row, quarantined rows included, and `AutonomousRegistry.start` refuses a caller-supplied `control_run_id` that any stored row holds with `DuplicateControlRunId`.
  - A rehydrated run whose owner lease could not be checked records what was observed: `_REHYDRATION_OWNER_LEASE_ABSENT_ERROR` when the file is absent or another file is at its path, `_REHYDRATION_OWNER_LEASE_UNREADABLE_ERROR` when it could not be read. `autonomous_owner_lease_is_released` raises `AutonomousOwnerLeaseAbsent`, `AutonomousOwnerLeaseReplaced` or `AutonomousOwnerLeaseUnreadable`, each an `AutonomousOwnerLeaseError` and a `RuntimeError`.
- BREAKING: the memory-only approval path is removed; a decision stands only as a recorded vote. `ToolDispatcher` and `build_tool_dispatcher` no longer take `request_approval`, `RequestContext.request_approval` and `server.RequestApproval` are gone, and `_make_request_approval` and `_legacy_request_approval` (the pending-tools queue callback, its `tool_approval_request` event with no ledger row) are deleted. A tool that needs approval on a run with no approval route (`NoApprovalRoute`: an `easy` embedded agent, a dispatcher built without a route) is refused with `approval_required` and never dispatched; `requires_approval()` answers `False` for such a run. `approvals._record_vote_and_unblock_locked` no longer answers a pending entry that has no ledger id from memory: it answers 404 `Approval request not found` and puts nothing on the entry's queue. The `06-tool-approval` and `07-full-production` examples pass `approval_route=session.approval_route`. The transport types that existed only for that callback are deleted with every export of them: `TransportApprovalRequest`, `TransportApprovalResult`, `ApprovalCallback` and the `ApprovalRequest` / `ApprovalDecision` aliases of them in `agent_gateway`, `agent_gateway.tool_dispatcher`, `agent_gateway.tool_dispatcher_helpers`, `agent` and `agent.interactive.tool_dispatcher` (the ledger's own `approval_policy.ApprovalRequest` and `ApprovalDecision` are unchanged).
- `/control/skills` `profiles` is now nullable. `null` means the catalog did not derive eligibility, not that the skill is eligible for no profile. The compiled Hank catalog still projects the derived `eligible_profiles` list.
- BREAKING: an approval is decided by a human caller only. `POST /chat/tool-approval` and `POST /control/runs/{run_id}/approvals/{approval_id}` read the caller kind of the bearer they are given (`AuthManager.verify_token_caller_kind`) and answer 403 for anything but `human`: `code: "approval_requires_human_caller"` for an agent's bearer (the delegated tool-callback bearer, a session opened on the `mcp` channel, a dispatched run's or a detached child's own session) and `code: "caller_kind_unresolved"` for a session no door classified. Neither an approval nor a denial is recorded. `approvals.require_human_caller(caller_kind)` is the one rule both doors call. With no `credentials_resolver`, `/chat/init` now mints the session's caller kind from the caller's `context.channel`, as `/control/session` already does, so a client that opens a chat session without naming a human client channel can no longer approve. A session rebuilt for a root continuation carries the caller kind its channel is minted with.
  - The exception that a rebuilt session took its kind from its recorded channel is gone. A rebuilt session now keeps the caller kind recorded by the attach that names its job (entry below).
- BREAKING: every `GATEWAY_USER_KEYS` row states its `holder`, `person` or `process`. With a credentials resolver, the holder, not the channel, is the session's caller kind (`person` -> `human`, `process` -> `agent`).
  - `ResolverResult.holder: KeyHolder` is a required keyword-only field, validated by `auth.parse_key_holder`. Every resolver, test fakes included, must state it.
  - `session.caller_kind_for_holder` mints the kind at `/chat/init` and `/control/session`. Without a resolver the claimed channel still decides, through `caller_kind_for_channel`.
  - `_narrowed_mcp_gateway_user_keys` copies `holder` into each autonomous child's roster and refuses an `mcp` entry that is not `process`. `placed_children_key_row` states `process`.
  - `runner_session_events.build_attach_event` takes a required `caller_kind` and records it. The restore reads it back from the attach that names the resumed job, through `session.parse_recorded_caller_kind`: absent or null means unclassified; any value other than `human` or `agent` refuses the restore.


- BREAKING: a tool card is titled by the `title` its producer declares on the tool definition (a local product spec, an add-in spec, an MCP server's `Tool.title`, which `mcp_client_connections` now carries onto the definition), never by a label the gateway reconstructs from the tool's name or arguments. `resolve_display(tool_name, redacted_input, tool_definitions)` reads the definition that names the tool; a tool whose producer declared no `title` has no `display`, and the pane names it by its tool name. The hand map `_SEED_MAP`, `_humanize_tool_name` and the concept-name formatter are deleted (`Fms report sniff test`, `Pulling PCTY WeightedAverageNumberOfDilutedSharesOutstanding`: B2-7); a `get_metric` card's detail no longer carries the concept key. `AgentSDKRunner` takes `get_tool_definitions` so its `tool_call_start` reads the same declarations as the native runner. `title` is not a provider wire key: `hank_model_transport` projects it out of Anthropic tool definitions.
- `/api/control/session` mints `GatewaySession.caller_kind` as `/api/chat/init` does. With a credentials resolver it comes from the key's holder (entry above). Without one it comes from the claimed channel (`human` for a human client channel, `agent` for `mcp`, unset for any other). `AuthManager.verify_token_caller_kind` used to answer `None` for every control session, so a product door that needs the caller's kind refused them all.

### Fixed

- A resumed ask that is still pending presents again under its binding and its stored nonce. `park_executable_binding` for an ask whose binding is unclaimed and whose request is `created` or `pending_user` keeps the stored nonce (the caller's fresh nonce is not applied) and accepts a different `call_index`; another job, call, tool, tenant, prepared bytes, backend, credential generation or any other dispatch-context key still refuses (`call_identity_mismatch`, `tenant_mismatch`, `operand_mismatch`). The ledger change above made it refuse `nonce_mismatch`, so a retry after a producer died while parked failed as `planned_write_authorization_persistence_failed`.
- A sub-agent whose ask has no root-turn snapshot resumes on the bind its own journal's assistant message carried (the runner's own journal, read-only), as before the ledger change, so a parked model-fallback hop is no longer lost; a dispatcher without an approval store or a spawning context no longer fails with `AttributeError` before admission.
- Chained batch retries retain completed/STOP-gated and excluded blocked/unavailable child outcomes with their original job/run identities even when the intermediate retry writes no sibling run rows. Retry seeds follow the cycle-guarded `prior_batch_id` chain for the newest recorded pipeline result per ticker; runs alone never fabricate stage records. Recomputed choose routes invalidate direct and transitive downstream stages with `route_input_required`. The retry door explicitly supplies the source batch id, and `_retry_spec` refuses an invalid stored source id with HTTP 500.
- Placed-runtime approval asks and rehydrated pending-approval reads: `ToolDispatcher._resolve_tool_class` reads `declaration.semantics.effect` for registered local and MCP tools before falling back to legacy server-policy lookup, so registered local tool approval requests carry their declared `ToolEffect` (`ToolClass` for every non-`preview` write effect instead of `""`, which `RemoteApprovalRequestStore` refuses as a malformed payload over `/egress/approvals`); and `control_plane/runs_helpers._autonomous_pending_approval_refs` reads a run's undecided asks directly from `ApprovalRequestStore.list_pending_requests_for_run` instead of scanning `record.event_lines` (`_autonomous_requested_approval_ids` is deleted), preserving `completion.pending_approval.refs` when a run row is rehydrated onto a replacement placement root with no local event log.
- `ProcessReap.group_kill_confirmed` is true exactly when the run owner delivered SIGKILL to the owned process group while it was verified live, whichever of its paths sent it. `AutonomousRegistry._signal_owned_process_group` records the delivery on `AutonomousTask.process_group_kill_delivered` (in memory, never persisted), and the reaper writes the reap and its cleanup-error check from that one fact. Before, only the reaper's own final kill was recorded, so a gateway shutdown's SIGKILL at its grace, or a cancel's at its window expiry, that ended the group first left `group_kill_confirmed=false` (the reaper's kill then found the leader already reaped) and the run's completion read unfenced. A group the run's sentinel ended itself when the owner closed its lifeline is not an owner delivery and stays unrecorded.
- `POST /api/control/runs` applies the channel's profile allowlist (`GatewayServerConfig.channel_profile_allowlist`) to the `profile` it is asked to launch, as `/api/chat/init` applies it to a turn's: a session on a channel admitted only to `community` dispatching `analyst` is refused `403 Profile 'analyst' is not permitted on channel 'discord'` before anything is spawned. The rule has one owner, `channel_profile_policy.require_profile_permitted_on_channel`, which chat init and the dispatch both call; `app.state.channel_profile_allowlist` carries the config. The refusal is a `NamedRefusal` (code `profile_not_permitted_on_channel`, the new `forbidden` transport, 403), so the jobs run owner, which also dispatches through `dispatch_autonomous_run` under the deployment's constant profile, records it as the job's launch refusal instead of a storage failure. A channel the allowlist does not name is unrestricted, and a session without a channel is not partitioned. The dispatch used to take any profile from any control session.
- An autonomous run that ends closes the asks it left pending. When the registry settles a run in a terminal state (`_reap_owned_process`, and its crash fallback), `AutonomousRegistry._close_pending_approvals` reads the run's pending rows from the approval store (`list_pending_requests_for_run`) and denies each through `terminalize_pending_for_cancellation` with no outbox delivery: `run_cancelled` when the run ended cancelled, or when `cancellation_requested` is set and its canonical state is not `completed`; `approval_store.RUN_ENDED_REASON` (`run_ended`) for any other ending. Only a cancelled run outside gateway shutdown fences unacknowledged persistent grants. `AutonomousRegistry.close_pending_approvals_of_terminal_runs()` does the same at gateway startup, before a vote is served, for runs that ended earlier. A parked run (`awaiting_approval`) has not ended and keeps its ask. The rows are read from the store, not from the run's request events, so a row whose event was never recorded or was not rehydrated is closed too. A close or store read that fails records the error per run and retries with bounded exponential backoff in the live registry until closed or gateway shutdown (when the next startup pass takes over).
- Autonomous close failures and terminal error causes escape NUL, strip edge whitespace and stay within the control report's 20,000-character reason limit, including empty exception messages and newline-terminated child errors.
- A vote on an autonomous run's ask whose row is already decided is answered by the vote owner (`_record_vote_and_unblock`) whatever the run's state: the replay result (`outcome: already_decided | conflict`, the row with its `decision_reason`, `state_unchanged: true`), `410` for an expired row, `404` for a row that names another run. It used to answer `409 Autonomous run is not running` for an ended run even when the row was denied. The 409 remains for a row still pending on a run that is not running.
- `paused` is the owner's recorded pause, not an OS signal. `AutonomousRegistry.pause` records `AutonomousTask.pause_requested_at_ns` once its `operator_pause` record is on the inbox (an append that fails records nothing, so a retry appends) and persists it in the manifest; the reaper settles an `operator_pause` interrupted terminal as `paused` only when that field is set, and otherwise as `interrupted` with cause `operator_pause` (a SIGUSR1 stop included). A repeat pause finds the recorded intent and appends nothing, including after the child has emitted its terminal.
- A result of `status: unavailable` carrying a typed `error_type` (Risk's `get_trading_analysis` when a transaction provider is in cooldown) settles as a tool failure in `classify_semantic_tool_error` and, for `transaction_provider_unavailable`, as `upstream_failure` in `classify_tool_error_type`. The tool door projected it as HTTP 200 / exit 0 while the owner's REST route answered 503 (R24, `interface-independent-domain-foundation`); an `unavailable` read with no typed refusal stays an answer.
- `transaction_provider_unavailable` stays a settled semantic outcome in `_classify_failure_payload` before text matching, so an owner message that names the REST route's 503 (or `429` / `overloaded`) is not retried in-process. `classify_semantic_tool_error` keeps a present integer `retry_after_seconds` from that payload, and the tool door carries it in `data` beside `code` / `sub_code`.
- An autonomous child's sealed session authority carries the launching session's enrolled capabilities (`OrdinaryAutonomousSessionAuthority.capabilities`: sorted unique supported names, signed in the launch envelope and returned by `to_gateway_session()`), taken from the `capabilities` that `AutonomousRegistry.start` receives: a control resume passes its resuming session's current ones, and `continue_approval` passes the parked source run's, so an approved call's successor holds what its source held. Launch admission read an enrolled invite's `enrolled_idea_workbench_write` and admitted the child, but the child's own dispatch rebuilt its session with no capabilities and denied the route admission had granted (`start_quant_research` answered `role_policy_denied`).
- `get_background_result` tells the parent the truth about a parked child. An approval park reads `awaiting_approval` with `completed: false`, and `wait=true` returns at once instead of blocking on the human. Once a park is decided and continues as a successor, the source's read names that successor instead of a pending decision. A `wait=true` read also no longer returns `running` while a child whose skill-result settlement overran the completion wait commits its terminal state.
- `classify_semantic_tool_error` carries the owner's typed repair facts on a `status: error` result as `data` (`reason`, `got`, `fix`, `example`, `next_call`), read from `error.data`, then an FMS envelope's `fms_error.data`, then the result's own `data`; the message no longer folds `fix=`/`example=` text. Risk's research adapter returns an FMS refusal as `error: <string>` beside `fms_error`, so the model-visible `next_call` was written as null while the repair call (for example `preview_patch_ops`'s bounded `filings_read` window) sat in `fms_error.data`; the runner now reads `next_call` from the classified `data`.
- A parked (`awaiting_approval`) autonomous run rehydrated after a gateway restart reads `terminal_manifest_committed=True`, as it did before the restart: the reaper's terminal commit writes that outcome.
- A finished run whose runner rebuilt its task registry from a whole durable log reads child coverage `current`, so `read_workflow_completion` no longer lists `children:unknown_epoch` for every real autonomous child. BREAKING for direct callers: `TaskRegistry.load_from_events(events, *, complete)` requires the caller's statement that `events` are every durable task event from the log's first sequence; only such a replay, even an empty one, establishes coverage `current` with an authoritative `count`, and a registration with no durable completion stays a raw `parked` row. The runner's rebuild states `complete` when its strict snapshot has no erasure cutoff (`cutoff_seq == 0`) and the `max_retained` cap cut no older entry; a cut or cutoff replay, the single-task lookups (`_lookup_task_in_log*`, fork ledger, learning-fork host) and a replay that `load_from_events` refuses partway stay `unknown` with `count: null`.
- Run reads take pending approvals from the approval store's rows. `read_autonomous_run` and `list_autonomous_runs` resolve each ask the run's events name through the store (`pending_user`, `request_id` equal to the control run id, owner-checked) and pass those refs into the projection; the event-derived count is gone, and with no store reachable `read_workflow_completion` reports pending approvals unknown rather than zero. `AutonomousRegistry.run_for_task` is the delivery drain's lookup. No `control_plane` module reads the registry's private task map.
- Cancel gives the child a bounded window to deliver its acknowledged terminal. Under `CANCEL-STOPS-THE-RUN-FIRST-2026-11-11`, `AutonomousRegistry.cancel` runs first — waiting up to `_CANCEL_SHUTDOWN_WINDOW_SECONDS` for the child's acknowledged root terminal before interrupting (a terminal the drain has received or is acknowledging is not discarded, and a parked child is not signalled) — and `cancel_autonomous_run` then closes pending asks via `AutonomousRegistry.close_pending_approvals_for_cancel`. An unanswered window is a `ShutdownWindowExpiry` on the terminal manifest. `read_workflow_completion` returns it as `durable.shutdown_window_expiry` (`source` `autonomous_registry`) with `consistency` unknown and `child_completion:shutdown_window_expired`, and does not fabricate the child's journal or obligation facts.
- A cancel's shutdown window opens once. A later cancel does not reopen it or send SIGTERM again; it waits for the reaper. Only the cancel that still finds the window open records the expiry and ends the process group. An approval the child requests during the window is denied when `cancel_autonomous_run` returns or raises unsettled, including a child that parked during the window. A cancel that already holds the child's terminal, and sent no kill, says the run did not settle after its terminal was received.
- A caller-supplied `control_run_id` is reserved synchronously at `AutonomousRegistry.start`, before the mutation lock and before any await, so a second start for that id raises `DuplicateControlRunId` while the first is still in flight. The reservation is released when start returns: a registered task then holds the id, and a start that fails before registration leaves the id usable.
- A run read no longer fails when the approval store does not answer. `_autonomous_pending_approval_refs` returns unknown (`None`, listed as `pending_approval:unavailable`) and logs the store error, so `read_autonomous_run`, `list_autonomous_runs` and the responses of a dispatch, resume, message or cancel that already happened stay readable. `_autonomous_run_from_task` takes `pending_approval_refs` as a required keyword, and schedule run-now passes the store's refs instead of the default that read unknown. `AutonomousRegistry.start` no longer parses a supplied `control_run_id` a second time; the reservation decorator's parse is the one.

## 0.32.1 (2026-11-07)

### Fixed

- The `agent-workflow-contracts` floor is `>=1.3.0` (was `>=1`). 0.32.0 imports `SelectionLane` and `project_report_envelope_receipt`, new in 1.3.0, so it fails at import where an older contracts release is already installed.

## 0.32.0 (2026-11-07)

### Fixed

- Web session creation no longer posts the legacy v1 resolver body. User-key drivers always lease through the v2 user-key client, so Risk's `user_key_missing` becomes the typed `SessionDriverUserKeyMissing` ("connect your Anthropic API key") instead of `401 auth_failed` surfaced as `credential resolver unavailable (stage=web)`. Non-user-key web drivers use direct operator config with `allow_service_for_interactive=False`; no legacy web resolver branch remains.

### Added

- Tool results age out of the request history (L4, `docs/design/live-run-token-efficiency-2026-11-06.md`). `tool_result_aging.age_tool_results` swaps a registered tool result for its stub once `tool_result_aging_after_replies` assistant replies follow it, stepped every `tool_result_aging_step_replies`; the stub carries a head, the result's identifiers and a `spill_ref` that `tool_result_read` resolves to the full retained content. The receipt registers a stub only for a successful result of a tool outside `INSTRUCTION_RESULT_TOOLS` (`invoke_skill`, `docs_fetch`) whose model-visible content exceeds `tool_result_aging_min_chars`, and records it on the durable `tool_call_complete` as the optional `aging_stub`; `SessionContextBuilder.aging_stubs()` reloads them when a history is rebuilt. `tool_result_aging_after_replies` defaults to `null` (off): requests are then byte-identical to before.

- The run route reaches the gateway's authority load and its children (`LIVE-AGENT-RUNS-ON-DEV-POOL-ONLY-2026-11-05`). `HANK_RUN_ROUTE_FILE` joins the child-environment and MCP stdio allowlists, so a child's `model_authority.current` loads the route its parent loaded; the pane's saved-preference check passes the policy's `run_route` (`saved_preference_ineligibility(..., run_route=)`); `CapabilityExecutionResolver` reauthorizes durable binds with it (`reauthorize_capability_bind(..., run_route=)`) so the pool's service credential that served a bind serves its resume and refresh. A process started without the variable has no route and behaves as before. Contract: `docs/reference/model-authority.md#the-run-route-setting`.

- A gateway hands every child a run-route value (C3 `b17e5b89`). `_positive_autonomous_child_env` and `build_mcp_env` set `HANK_RUN_ROUTE_FILE` from `model_authority.run_route.handed_run_route_env`: the gateway's own path, or `""` when it has none (`:8000`), so a child never takes the top-level-entry rule and reads the operator file. `HANK_RUN_ROUTE_FILE` leaves the child-environment and MCP stdio allowlists, because it is handed, not filtered.

- User-owned Anthropic and OpenAI API keys (design `user-provider-keys-2026-11-03`): `agent_gateway.user_provider_keys_client.RiskUserKeyClient` (Risk v2 `/resolve-credential` and `/api/internal/user-provider-keys`, v2 HMAC over the exact posted bytes, strict parse at entry). Interactive sessions and batches carry `user-key:<risk_user_id>:<provider>` handles leased from the user's own keys, never a deployment key; a user with none gets "connect your <Provider> API key". `agent auth login anthropic|openai --api-key --user <name>`, `auth status`, and `auth logout --key <fingerprint> [--disable|--enable]` enrol through Risk (replacing the OpenAI login refusal); nothing is written to gateway files. An exhausted owner seat rebinds to the user's key through a fresh bind (route from the registry, never the seat's); the tool dispatcher admits only that service→user replacement. `GatewayServerConfig.service_admission` (`ServiceAdmissionCheck`) scopes in-scope service handles to the owner seat and Bedrock, per user.

- Metered paid seat from a verified V4 work authorization. `CommercialWorkStartGate(metered_seat_minter=...)` and `gate.metered_seat(verified_claim, session=, request_id=)` verify the turn's token (`WorkAuthorizationVerifier.verify_token`: signature, window, claim, request and session; `verify_for_attach` still checks the bind's money facts) and mint a `MeteredSeat` before the turn binds. `prepare_session_driver_turn(..., metered_seat=)` binds it as the provider's only handle, `authorize_request(..., metered_seat=)` attaches the authorization only to that bind (`commercial_metered_seat_unbound`), and consumption stays once-only. `/chat/init` opens a session whose driver provider has no user key (`auth.SessionDriverUserKeyMissing`) only when the request's `X-Hank-Commercial-Claim` passes `gate.verify_session_claim` (the same claim verifier and owner check as `verify_claim`). That session (`GatewaySession.metered_pending_provider`) holds no credential, and a turn without a metered seat is refused `credential_unavailable` / `user_key_missing` before any spend.

- User-key pools serve leases for `refresh_after_s` (60 s) and re-resolve after the TTL, after a provider failure, and once before a typed empty outcome; async callers lease off the event loop. Hosted edge keys are named by Risk's fingerprint in ledger rows and pool state. A user-key 429 cools that key and rotates, or raises `UserKeysRateLimited(retry_at)`. Autonomous children lease through the parent's `/internal/autonomous/user-provider-keys`, bound to the authenticated session's `risk_user_id` (no resolver HMAC key in the child). Restored sessions keep their enrolled/unavailable user-key providers. Spend `run_owner` uses the Risk id only when positive. A metered turn admits only its authorized provider's service handle. Sessions on an owner seat, Bedrock or an R4 provider start during a key-service outage with Anthropic/OpenAI marked `key_service_unavailable`. Pasted-key init failures return `credential_unavailable` with their typed reason instead of HTTP 500. Requires `hank-contracts>=1.8.3`.

- Bearer-authenticated `GET /api/chat/history` projects display-only base-chat
  messages from the session's existing durable log, including rotated segments
  and init-bound resume/fork reads before the first turn. Schema v1 pages return
  ascending sequence-based text entries and an exclusive older-page cursor
  (`limit` defaults to 50, maximum 200), exclude operator/sub-agent internals and
  non-text payloads, and use private no-store caching.

- An operation can declare the routes it cannot run without: `AgentOperationSnapshot.essential_routes` (omitted from dumps when empty; skill `tool_refs` carry `essential: true`) and `OperationDeclaration.essential_routes`. `resolve_operation_authority` returns `OperationUnavailable(code="missing_route")` with the typed `missing_routes` field before any child exists when the session does not hold one, even if another route satisfies every declared capability. `admit_operation_tools` takes `exposed_route_ids` to map canonical route ids to the caller's exposed names; `run_agent` errors carry `details.missing_routes`.
- Interactive child-scoped interruption: `POST /chat/background/{task_id}/interrupt`, `hank interrupt <task_id> --session <name>`, and TUI `/interrupt <task_id>` request `user_interrupted` through the owning live runner's task registry. They do not refresh/replay control requests or cancel the parent; resume remains `run_agent(resume=<task_id>)` after durable interruption.
- One approval owner: `single_user_policy.py` decides, for every route, whether a tool call needs a human, from two typed `run_settings` keys. `approval_policy` is `approve_all` (default) or `ask_all`; an unknown value is refused at load and `live_orders_only` is not accepted. `approve_live_orders` (default `false`) is a boolean: a live order (`irreversible`) asks until it is `true`, in either mode, and `fresh_human_owner` always asks. `ask_all` also asks for every class except `read`, `support` and `pure_transform`. `code_execute` is a `pure_transform` and never asks in either mode (containment is the sandboxed backend, not a card); the backend predicate, the name-keyed branch and the duplicate approval lists are removed. Headless, scheduled and autonomous runs pin both values at launch: the parent snapshots them in `AutonomousRegistry.start()`, persists them on the run (`launch_approval_settings`), signs them in the launch envelope workload (`approval_settings`) and has every successor copy its source's snapshot; the child pins the verified value, and `run_autonomous` binds them for in-process callers. An approval resume of a run that predates the pin is refused with `ApprovalSettingsPinError`, and `ChildContinueOutcome` gains an optional `detail` that the non-root vote response carries as `continuation.detail` beside `continuation.status`.

### Fixed

- An exact raw-patch (`apply_patch_ops`) approval whose plan carries a whole-filing source text no longer fails `planned_write_authorization_persistence_failed` on the approval audit record's 512 KiB limit. `RegisteredMcpRawPatchAuthorization.materialize_approval_display()` is the request's display copy: strings past `APPROVAL_DISPLAY_MAX_STRING_CHARS` keep a bounded head plus their length and SHA-256 (`approval_policy.bounded_approval_display`). `approval_arguments_hash` and the prepared payload still bind the exact arguments; the dispatcher and SDK approval paths both use the display copy. The audit writer's limit and record shape are unchanged.

- `classify_tool_error_type` settles a result whose producer sets `validation_error: true` as `bad_input` unless a named code takes precedence: a declared family, `*_not_found`/`permission_denied`, an authority code (`role_policy_denied`, `operation_unavailable`, ...), `needs_decision`, or a timeout, cancel or server-down code. So a flagged typed 404 stays `integrity_refusal`. The flag outranks the outcome inferred from the refusal's text, which carries caller-supplied aliases: an alias like `10-K p. 512` no longer turns a refusal into `upstream_failure`. The Risk research adapter marks every typed caller refusal this way. `preview_patch_ops` with a quote its verified handle text does not hold (`error_type: fms_invalid_judgment`, `unverified_citation`) used to reach the tool door as HTTP 500 `operational_failure` with `state_unchanged: false`; it now answers 400 `bad_input` with `state_unchanged: true`, keeping the code and `sub_code` in `data`.

- A turn that emits only thinking past its authority role's `thinking_without_progress_seconds` now ends with typed `thinking_without_progress`, naming the session and the follow-or-retry action. It is not retried, hopped to another model, or settled as a partial answer. Real text or tool-use output permanently disarms the bound; the existing silent-peer watchdog is unchanged.
- Ollama `transport` credential failures rotate to the pool's sibling credential before considering a `provider_outage` model hop. A stub stream that raises `ReadError` after a thinking delta completes on the fresh key without restarting on the failed key or hopping models.

- No gateway-spawned stdio MCP child shows FastMCP's banner or checks PyPI for updates. `build_mcp_env` sets `FASTMCP_SHOW_SERVER_BANNER=false` and `FASTMCP_CHECK_FOR_UPDATES=off` (`MCP_CHILD_FIXED_ENV`) in every child it builds, so a plain `mcp.run()` makes no outbound call and does not stall its spawn where the resolver does not answer. A server entry's own `env` still overrides either.
- The stdio startup bound measures progress, not wall seconds. Each connect step (`initialize`, `list_tools`, the stability check) still ends at `startup_timeout` for a child that spent no CPU in that window, is gone, or cannot be found; a child that did spend CPU (itself and its descendants, at least 0.1 s) gets another window, up to three bounds after its spawn. The child is found by a per-spawn `AGENT_GATEWAY_MCP_SPAWN_ID` in its environment and measured with `psutil`, now a declared dependency. A step that ends raises `McpStdioStartupBoundError` (a `TimeoutError`, so classification and retries are unchanged) naming the server, step, pid and `outcome` (`stalled`, `died`, `busy_past_ceiling` or `unobserved`). Streamable-HTTP steps keep the plain bound.
- `classify_tool_error_type` classifies `tool_result_read`'s declared refusals instead of leaving them `operational_failure`: `spill_unavailable` is `bad_input` and `spill_access_denied` is `integrity_refusal`. The direct tool door (`POST /api/chat/tool`) runs no job, so its `tool_result_read` has no reading job and answered a raw HTTP 500; it now answers 400 `bad_input` with the refusal's message and its `session_query` `next_call` (CLI exit 2). Chat's `tool_result_read` returns the same refusals; only their error `type` changes.
- `AgentSessionLog` proves every append and tolerates one torn mid-file line. After each locked write, `append_sync` and `append_terminal_pair_sync` compare the active file's size with its size before the write plus the bytes written and raise `AgentSessionLogCurrentIntegrityError` on any difference (the terminal pair's existing rollback runs before it raises). A strict current scan (`query_current_strict*`, `latest_seq_current_strict*`) steps over exactly one newline-terminated torn line, names it in `AgentSessionLog.quarantined_lines` (`AgentSessionLogQuarantinedLine`: path, offset, length, sha256, reason, neighbouring accepted sequences) and logs it once, so one torn append no longer fails every later terminal persist; the first entry after it only has to advance the sequence. A second torn line, an unterminated tail and every structurally ambiguous envelope still raise. A regression runs two spawned processes appending a 178 KB line and a terminal pair to one log under a deterministic mutex handoff.
- `agent_gateway.production_identity` (`is_production_runtime`, `require_production_runtime`, `ProductionSendHeld`) decides from the module's file location whether a process is a production runtime: the local shared gateway runtime's `versions/<version>/ai-excel-addin/` tree or the hosted deploy root `/var/www/agent_gateway`; an isolated instance or checkout is not. It reads no environment variable. `send_telegram` (and so `deliver`'s `DeliveryConfig` Telegram delivery) raises `ProductionSendHeld` before any request, `deliver` logs it as a hold, and the Telegram approval-notification sender fails the outbox row as `ProductionSendHeld` (`failed_retryable`) before reading its destination. `send_webhook` raises `ProductionSendHeld` the same way, and `deliver` logs the hold apart from a failed delivery.
- `hank.completion` raises the typed `unsupported_operation` error (`next_call` `None`) naming that no gateway-executed completion capability is defined, before any bind, task or usage row. The default `general_completion` leaf operation, bound to EDGAR's service-scoped `edgar.general_completion`, is no longer registered; `hank.judge` (`citation_review`, `verification`) executes in the gateway.
- Session archives include known users' OpenAI-era logs with the provider epoch suffix after the user id, restoring their prompts, spills, and rotated segments alongside unscoped logs.
- Autonomous children preserve the parent's seven private EDGAR state-directory bindings, so their `edgar-financials` MCP process uses the isolated instance's writable state rather than the read-only pinned source tree.
- A present but unreadable, non-JSON, non-object, or non-object-`mcpServers` MCP config file now raises `McpConfigError` from `read_claude_config` (and fails `McpClientManager` startup) instead of being read as an empty config; an absent file or no path is still `{}`. `read_claude_config` no longer takes `logger`.
- `TunnelEndpoint.feed` requires every documented frame field with its exact type and strict base64; a malformed frame raises `TunnelFrameError` (a `TunnelClosed`), and a `req` frame with malformed fields is answered with one `fail` frame without reaching the handler. Previously a non-object control body became `{}`, invalid base64 became an empty body, and ids/methods/headers were coerced with `int()`/`str()`.
- The spill manifest is parsed once for `reconstruct_spill_manifest` and the exact reader: `schema_version` must be the integer `1` (`True` was accepted), and truncated manifest, index or chunk JSON raises `SpillError` instead of `json.JSONDecodeError`.
- `tool_result_read`'s `spill_unavailable` refusal keeps the manifest reader's own cause (`unsupported spill manifest schema_version`, `spill manifest is not valid JSON`, `spill manifest is not UTF-8`) instead of the single `spill manifest integrity mismatch`, and carries `next_call`: `session_query` of the producing call (`tool_call_id` from the journal's recorded publication of that spill set), `null` when the journal holds none.
- `CommercialClaimVerifier` refuses a claim payload whose `schema_version` is a bool or whose `environment` is not a string with `CommercialClaimError` (`unknown_schema`, `invalid_environment`) instead of accepting `True` or raising `TypeError`.
- `load_subject_assertion_public_keys` refuses a duplicate key id (`invalid_public_keys_config`) instead of letting the later key replace the earlier one.
- A compact string in a chat request body whose embedded `iss` is not a string is ordinary text for the commercial bearer-material check; it no longer raises `TypeError` out of request validation.
- A mistyped stored model preference or preset column raises `StoredPreferenceError` (a `ValueError` carrying `column`, `scope` and `capability_id`), and `POST /chat/init` (and any route that reads the store) refuses with HTTP 409 `stored_model_preference_invalid` naming the column and a `next_call` (`DELETE` of that preference or preset); `/chat/init` returns the refused session's `session_token` so the repair call is usable. Previously the caller saw HTTP 500 `internal_error`.
- A web request refused because subject-assertion verification is not configured, or its replay cache is saturated, now returns the 503 `credentials_unavailable` body with a typed `reason` (`web_subject_verification_not_configured` / `web_subject_verification_replay_cache_saturated`) and a `next_call` (`SubjectVerificationUnavailable`), on `/chat/init` and the control session. Previously `/chat/init` returned the generic `auth_failed`; the control session already returned `credentials_unavailable`, but without the typed reason or repair hint.
- A docker or kernel cell's `timeout_ms` bounds only the cell's own compute: the clock is armed by the runner's `started` frame, not by the cell frame's write, so a session's first cell no longer times out while its interpreter is still importing (28 of 90 first cells had not started at 5 s on a host at load ~90, and surfaced as `kernel lost`, `return_code` 124 and empty stdout). Boot is bounded separately by `CodeExecutionConfig.kernel_boot_timeout_ms` (default 60 000); a boot that outlasts it returns `error.code` `kernel_boot_failed`, `timed_out` false, and discards the kernel.

### Removed

- `CodeExecutionConfig.max_timeout_ms`: nothing read it, and `code_execute` accepts any `timeout_ms` at or above its floor. Drop the argument where it is passed.

## 0.31.1 (2026-10-30)

### Fixed

- Migrate the remaining `sub_agent` product and facade test consumers to
  `hank_model_transport`, and require transport `>=1.0.2` so installed consumers
  carry the run-owner/credential-tier spend attribution repair.
- Use CLI `0.8.18` for the matching gateway/transport runtime cohort.

## 0.31.0 (2026-10-30)

### Changed

- BREAKING: the model binding that serves a tool call rides `ToolExecutionContext.capability_bind`, stamped by the dispatcher from its current bind (so a model-fallback hop or credential rotation is what a handler reads). `GatewaySession.capability_bind` is gone: a handler that needs the serving model reads the tool context, not the session. Contract: `docs/closed/product-labelling-explicit-store-and-model-acceptance.md`.

- BREAKING: provider adapters, credential stores, transport contracts, execution
  binding, and one-shot completion calls move to `hank-model-transport>=1,<2`
  (import `hank_model_transport`). Import them from their new owner; the removed
  gateway modules have no compatibility reexports. The gateway keeps host
  authentication, capability resolution, and `transport_runtime.GATEWAY_SEND_PROMPT_RUNTIME`.
  Use CLI `0.8.17` for local execution against this package layout.
- Fixed the publish-before-park approval race: original-token votes for durable parks use durable continuation even before pending cleanup, preserving exactly-once execution of the original call.
- BREAKING: `GatewayServerConfig.service_auth_config_resolver` is called as `resolver(handle, user_scope=<effective run scope>)`. Implementations must accept the keyword; static already-resolved service configs may ignore it. Chat and authenticated or standalone batch runs pass their actual session/user scope, and startup-bound service materialization keeps the startup owner scope established at registration.

- BREAKING: `SkillProfile.max_structured_reads` and `OperationRuntimePolicy.max_structured_reads` are removed, and `max_structured_reads` skill frontmatter is no longer a declaration (an unknown key now lands in `metadata`). The structured-read counter still reports `structured_reads` on the session recap; nothing warns or refuses past a planned count.
- BREAKING: `skill_result_captured` no longer settles a succeeded child as `blocked`/`no_gate_produced` for a declared `result_requires_persist`; classification reads only the doors that answered. `build_skill_result_captured_event`, `SkillRunEventEmitter` and `sub_agent_skill_state` lose the `declared_terminal_doors` persist-expectation argument and `persist_expectation_doors`; `result_requires_persist` itself stays a declared field.
### Removed

- BREAKING: no run, child, fork or skill carries a per-call output-token cap; the bound model's registry `max_output_tokens` is the one ceiling. `select_run_max_tokens` requests it (credential `config["max_tokens"]` applies only when the provider reports no ceiling, and `normalized_run_config` no longer invents `16000`). This supersedes the 0.30.0 `run_autonomous` entry that made the admitted skill limit own `AgentRunner.max_tokens_override`: `run_autonomous` passes no override and `auth_config["max_tokens"]` is still not required.
- BREAKING: `max_tokens_override` is gone from `AgentRunner`, `AgentSDKRunner`, `spawn_sub_agent`, `resume_sub_agent` and the fork runner; `OperationRuntimePolicy.max_tokens` is removed. `make_run_agent_handler(default_max_tokens=...)` and `make_resume_handler(default_max_tokens=...)` are removed (the `64000` default is gone); the child run and a resumed child request the registry ceiling through `select_run_max_tokens`, and a fork handoff reads its last request or the same selector.
- BREAKING: a skill declares no output budget. `SkillExecutionLimits` has no `max_tokens` field (it carries no fields), and `skill_execution_limits_to_mapping` writes `{}`. The retired keys `max_tokens`, `max_turns` and `max_budget_usd` stay readable on persisted admission records and are dropped on read, never written back; skill frontmatter that still declares `max_tokens` is dropped, not refused.
- BREAKING: the quant research capability claim no longer signs `max_tokens`: `approved_budget` is `{"max_wall_clock_seconds": 5400}` and the verifier reads only that field. The claim wire is one-way, so deploy the worker before or with the issuer.
- BREAKING: the hand-written transport retry constants are gone, and one `RetryPolicy` owns both retries. `runner.STREAM_RETRY_MAX`, `STREAM_RETRY_DELAY` and `STREAM_RETRY_BACKOFF`, `tool_dispatch_classification.DEFAULT_MAX_TOOL_RETRIES` and `DEFAULT_TOOL_RETRY_POLICY`, and `RetryPolicy.max_delay_seconds` are removed. `tool_dispatch_classification.TRANSPORT_RETRY_POLICY` (`max_retries=3`, `base_delay_seconds=2.0`, `backoff_factor=2.0`) is the only value: the provider stream retry loop in `runner_stream_turn` and tool dispatch retry both read it, `retry_backoff_seconds(attempt, policy)` is plain exponential with no jitter, and a runner can no longer override the stream count or delay by attribute. Tool dispatch retries now make 3 further attempts after the first (was 2) and wait 2 s, 4 s, 8 s between them (was a random delay up to 0.5 s, then up to 1 s). Retry eligibility is unchanged: only reads, never an approval round-trip.
- BREAKING: `max_tokens` continuation is unbounded. `runner_run_loop_defaults.MAX_TOKENS_CONTINUATIONS` and `runner._MAX_TOKENS_CONTINUATIONS`, `runner_state.max_tokens_continuation_decision`, `MaxTokensContinuationDecision` and `NoToolUseTurnOutcome.max_tokens_decision` are removed, with the `max_tokens_terminal` outcome and `max_tokens_exhausted` failure: a run whose turn stops on `max_tokens` always appends the continuation nudge and goes on. `max_tokens_continuations` still counts them and `max_tokens_stops` still measures them.
- BREAKING: `AUTONOMOUS_OPERATOR_MESSAGE_LIMIT` (64) is removed from `autonomous_control_contract`: an autonomous run's operator-message queue is unbounded and the writer no longer refuses the 65th message. `AUTONOMOUS_OPERATOR_AGGREGATE_BYTES_LIMIT` (1 MiB of operator-inbox bytes) still bounds the inbox file.
- BREAKING: `agent_result_content.AGENT_RESULT_CONTENT_PAGE_MAX_BYTES` is removed with its re-measure-and-raise of a page; the page is already sized by `CHUNK_MAX_BYTES`.
- `providers/credential_pool.UNDECLARED_LIMIT_BLOCK_SECONDS` and `REFRESH_FAILURE_BLOCK_SECONDS` are removed. A pooled credential is parked only until the reset its provider declared; a limit with no declared reset, or a failed refresh, skips that credential for the current selection or rotation without parking it. Ollama Cloud's 24-hour monthly-quota park is removed with them.
- An autonomous resume's context carries the prior run's events, log, operator messages and tool results in full: the tail counts, the per-block clips and the 12 000-character total clip are removed.
- `AgentRunner` no longer raises when `max_resume_chain_depth` is not positive; the resume-depth counter stays.

### Fixed

- Foreground child approval continuations retain pre-park assistant tool calls: the shared journal registers the exact child session before its first model turn, and settlement no longer emits a late registration that cuts off the original call's lineage.

- Restored retained-input lineage in code cells: sourced dict/list results keep parent-issued references across sticky cells, `hank.input` selects operands, and `hank.derive` publishes expressions, exact selected observations and unsourced-input Findings without minting primary citations or refetching inputs. Native computation provenance and the flat source union remain unchanged. This supersedes the 0.30.0 derive-removal entry below.

- Exact Anthropic lookup no longer reconstructs an environment-owned operator token as caller-held transient material before environment reconciliation. Unscoped requests cannot bypass seat admission, and exact lookup remains read-only.

- Interrupted provider streams retain delivered text, reasoning and content blocks instead of regenerating the turn from its original messages. Retryable, credential and stall failures after output settle with `stop_reason="partial_stream_failure"` and error/retained-character details; `stream_retry` distinguishes `preserve_partial` settlement from pre-output `retry` and reports resumed, discarded and retained text/reasoning counts. Autonomous output keeps retained text and tool records; pre-output retry/backoff, credential rotation and model fallback are unchanged.
- Configured durable Usage V3 transport now meters ordinary authenticated turns with `COMMERCIAL_GATEWAY_ENABLED=false`; the flag selects commercial work authorization only. Observation-only events identify the authenticated session owner through `authenticated_subject`, preserve the exact capability bind and reported model, and carry null commercial lineage without reservation stops or settlement authority. Commercial payloads and digests remain unchanged. Requires `hank-contracts>=1.6,<2`.
- Fresh child runners sharing an authenticated execution resolver no longer repeat an Anthropic usage-limited primary and a denied Codex hop before reaching a valid Muse entry. The fallback owner carries failed chain positions only in resolver memory, keyed by the exact frozen selection, role and capability; reset expiry and genuine credential rotation revive earlier entries without cross-tenant or durable state, while selecting another account to serve a fallback hop leaves the failed entry's progress intact.
- Observation-only Usage V3 rounds estimated and provider-reported USD costs to eight decimal places with `ROUND_HALF_UP` before hashing and persistence, matching Risk intake precision. Unreported costs remain null; existing commercial cost bytes are unchanged.
- Funded approval continuations look up the session's consumed work-start context and spend ledger by their exact admitted root turn ID, restoring commercial lineage, irreversible rechecks and MCP restrictions before runtime assembly. Intervening funded turns retain separate contexts and ledgers; ordinary turns and their approval continuations remain observation-only without discarding parked funded authority.
- Retained and logged tool results now cross the secret boundary before preview, compaction and stream truncation: settled `result`, `final_tool_result_blocks`, runner previews and error logs, and new spill files no longer retain registered secrets or high-confidence credential patterns. `compact_model_tool_result_entry` gains optional `retained_entry` so the live model result keeps its prior content while durable previews and spill writes use the boundary projection.
- Anthropic environment reconciliation no longer retires generations when a process observes a subset or empty `ANTHROPIC_AUTH_TOKENS` / single-token value. Exact lookup reports `unobservable` for an absent or empty source and `superseded` for non-empty changed material; restoring the original value restores its original generation.

## 0.30.0 (2026-10-27)

### Changed

- Every personal OAuth subscription seat is bound to the deployment owner's run scope at the single credential-pool selection/rotation owner. Investment, standalone ambient auth, capability rebind, and jury materialization carry that scope; non-pooled Codex, OpenAI, and xAI OAuth material follows the same rule, and the hosted-only predicate copies are retired.
- BREAKING: code execution has one session-sticky Python kernel with a placement, not a host choice. `CodeExecutionConfig` drops `register_docker`, `register_subprocess`, `register_kernel` and `build_preamble` and gains `placement: Literal["local", "docker"] = "local"` and `readonly_mounts: tuple[str, ...] = ()`. `make_code_execute_tool_def(config)` takes the config alone and its input schema has no `host`. `build_code_execution` builds `KernelBackend` for `"local"` or `DockerBackend` for `"docker"`; `SubprocessBackend`, `host="auto"` fallback and the `skipped_backends` result field are removed.
- `DockerBackend` accepts `readonly_mounts`; each existing directory is bind-mounted read-only at the same path inside the container.

### Removed

- Removed `hank.derive`, its request frame and `derived` rows, along with sourced result carriers and `hank.input`. **Superseded by the Unreleased retained-input lineage repair:** those APIs and rows are restored; explicit derived arithmetic is not restricted to model-document/FMS workflows.

### Fixed

- `run_autonomous` no longer requires credential `auth_config["max_tokens"]`. The admitted skill limit owns `AgentRunner.max_tokens_override`; a missing admission or an undeclared limit leaves the override unset so `select_run_max_tokens` requests the bound model's registry ceiling.

## 0.29.1 (2026-10-23)

### Fixed

- The run-settings file is observed, never refused (fail-closed-local-guards; ruled 2026-10-10): a file that is not a JSON object, an unknown key or an out-of-range value logs one warning per file change and that setting's packaged default applies while the file's valid keys still apply. 0.29.0 raised `RunSettingsError` at the next read, which failed every in-flight run on one typo in the machine-wide file. `set_operator_setting` (the writer) and `pinned_run_settings` still raise.

### Added

- Every provider call's diagnostics and thinking reach the durable turn record: `StreamEvent` gains `provider_response_id`, `provider_request_id`, `service_tier` and `rate_limit` (all nine adapters; `providers/response_diagnostics.py` reads the header families), Anthropic `redacted_thinking` blocks land in `content_blocks` and replay to their own model, and `assistant_message.usage` / `turn_complete.usage` carry the four diagnostics plus `thinking_chars` and `redacted_thinking_blocks`. `stream_complete.usage` adds `reasoning_tokens_observed`, `provider_wait_ms` and `thinking_chars`; the spend-row attrs add the ids, tier, `stop_reason`, wait and thinking count; `UsageEvent` and the completion record carry the same fields.
- `TunnelEndpoint` single-frame response (`{"t": "resp", "id", "status", "headers", "b64"}`, `RESP_MAX_BODY_BYTES = 40_000`): when `single_frame_responses=True` is set or negotiated via `bootstrap` `tunnel_features: ["resp"]`, `_serve` sends non-SSE responses whose declared `content-length` and serialized frame fit `MAX_FRAME_CHARS` as one `"resp"` frame instead of `head` + `data` + `end`, raising the 200 frames/s pacer cap from 66.7 to 200 responses/s while keeping SSE and larger bodies streaming.

## 0.29.0 (2026-10-24)

### Changed

- Requires `hank-model-authority>=1.7.7,<2` (`model_authority.operator_settings`, the file machinery `agent_gateway.run_settings` shares with spend settings).
- The containment bounds come from the operator run-settings file (`~/.config/hank/run-settings.json`, override `HANK_RUN_SETTINGS_PATH`), not from `HANK_*` environment variables. `ContainmentSettings()` is live: each attribute read resolves the file (stamp-cached), so a change is in force at the next read without a restart; `ContainmentSettings(**overrides)` is pinned to the packaged defaults plus the overrides and never reads the file. A malformed file raises `RunSettingsError` at the read.
- Writer sessions climb the soft-budget ladder (steer, forced final, `soft_budget_abort`) when `writer_soft_turn_budget` is set; unset (the default) leaves them without one. The ladder reads its threshold, final factor and grace at run start.
- The autonomous child launch projection carries `HANK_RUN_SETTINGS_PATH` instead of the ten containment env names.

### Removed

- `resolve_containment_settings`, `ContainmentSettingError`, `CONTAINMENT_ENV`, `CONTAINMENT_ENV_NAMES`, and the `soft_turn_budget` / `soft_turn_budget_cap` fields: use `ContainmentSettings()` with `soft_turn_threshold(kind)`, or the `writer_soft_turn_budget` / `child_soft_turn_budget` / `fork_soft_turn_budget` fields. `HANK_MAX_SPAWN_DEPTH`, `HANK_SOFT_TURN_BUDGET`, `HANK_SOFT_BUDGET_FINAL_FACTOR`, `HANK_SOFT_BUDGET_GRACE_TURNS`, `HANK_CHILD_SILENCE_TIMEOUT_SECONDS`, `HANK_MODEL_CONTEXT_LIMIT`, `HANK_CONTEXT_WARNING_PCT`, `HANK_CONTEXT_PRESSURE_REMINDER_PCT`, `HANK_CONTEXT_PRESSURE_REMINDER_STEP_PCT` and `HANK_COMPACTION_TRIGGER_PCT` are no longer read.

### Fixed

- The spend-metering docs state what a failing `stream` writes: any exception an adapter's `stream` raises is one `error` row with the usage seen so far, including a precondition checked inside `stream` before a request is sent (Google Antigravity's missing `project_id`, an httpx adapter's missing client state), which is a zero-token, $0 row. A failure raised before `stream` starts writes nothing. No behaviour change.

- The spend-metering docs no longer say the ceiling check writes nothing: a refusal writes a zero-token `budget_blocked` row before `SpendBudgetBlocked` is raised. Only failures before `stream` starts in request params or client construction write no row.

## 0.28.2 (2026-10-23)

### Changed

- Requires `hank-model-authority>=1.7.2,<2` (ledger write-failure stop; `ledger_path` / `settings_path` take an environ).

### Fixed

- Spend metering classifies a credential by its entitlement before its wire form: `consumer_subscription` and `operator_personal_subscription` (`auth.SUBSCRIPTION_ENTITLEMENT_KINDS`) price as `oauth_subscription`, `local_unauthenticated` as `local_or_free`, and `commercial_byok`, `org_commercial` and `platform_metered` keep the wire mechanism (so the provider's vendor plan applies). A Muse device-login seat, which reaches the wire as a minted key, was counted as PAYG and refused under `freeze_payg`. `HOSTED_REJECTED_ENTITLEMENT_KINDS` is now built from the same set.

- A provider stream that raises after `message_end` (OpenAI/Codex `response.failed`) writes an `error` row with its usage, not `ok`; a consumer that stops reading after `message_end` is still a completed call.

- Any exception an adapter's `stream` raises writes an `error` (or `rate_limit`) row, including an OpenAI/Codex `error` event after `response.created` that maps no stream event. A failure raised before the stream starts (request params, client construction, the ceiling check) writes nothing. `ProviderCallMeter.stream` passes through any item that is not a `StreamEvent` untouched.

## 0.28.1 (2026-10-23)

### Fixed

- A credential rotation or re-rank no longer leaves the previous credential's `auth_mechanism`/`entitlement_kind` on the auth config. `AnthropicProvider` rotation and preparation material and the model-fallback rebind now stamp the selected member's class, and `merge_refreshed_auth_config` re-derives a stamp the refresh did not supply whenever the api key, auth token or auth mode changes. Before, a PAYG API key reached from an OAuth seat was metered as `oauth_subscription` (skipping `freeze_payg` and ceilings, ledgered at $0 PAYG) and the reverse refused a seat as PAYG.

## 0.28.0 (2026-10-23)

### Breaking

- Sessions no longer expire on the wall clock. `session_ttl_elapsed`, `session_admits_new_turn`, `GatewaySession.unit_of_work_in_progress` and `SessionStore.ttl_elapsed` are removed; a session token authenticates until the session is explicitly expired (session delete, `expire_session*`, run teardown). `session_ttl` / `expires_at` is an informational hint returned by `/chat/init`.

- `get_background_result` returns the task's live status/result at any time; the `background_result_auto_notify` refusal and the `background_result_contract_too_large` refusal (and its character cap) are removed, and an oversized result pages to completion.

- Skill-declared capabilities no longer bound tool grants: every route admitted by the operation's ceilings is granted, with a declaration only supplying binding metadata (`semantic_capabilities` no longer raises for a route targeting an undeclared, incompatible or ambiguous capability). Non-owner invite-role denial of `state_write` / `external_write` / `portfolio_config` tools is unchanged.

### Changed

- Every upstream LLM provider call writes one row to the machine-wide spend ledger (`model_authority.spend_ledger`): each `runner_stream_turn` attempt (retries and credential rotations included), each `send_prompt` and `provider_summarize` call, and each Agent SDK query. Rows carry the normalized tokens, the adapter's shadow cost (`NULL` when unpriced), the credential's `auth_kind` from `classify_auth_kind` over its wire mechanism (not `billing_mode`), its fingerprint, and the session/request/run/skill attribution; success, provider errors with or without usage, cancellation and watchdog stalls each write exactly one. A call that fails locally before any request could be sent writes nothing. `send_prompt` rows take their call site from an enclosing `spend_context(call_site=...)` when one is active, else `send_prompt:<channel>`; `provider_summarize` gains a `call_site` keyword (default `compaction`).

- A `payg_api_key` call is checked against the shared spend ceilings (`~/.config/hank/spend-settings.json`, `python3 scripts/hank_spend.py set ...`) before it starts. A breach, or a spend ledger/settings file that cannot be read, writes a zero-token `budget_blocked` row and raises `agent_gateway.spend_metering.SpendBudgetBlocked` naming the breached ceilings; `AgentRunner` ends the turn with that error and never retries, rotates credentials or falls back on it. OAuth and local credentials are never refused.

- The autonomous-child environment allowlist carries `HANK_SPEND_LEDGER_PATH`, `HANK_SPEND_SETTINGS_PATH`, `HANK_SPEND_REPO`, `HANK_SPEND_SERVICE`, `HANK_SPEND_INSTANCE_ID` and `HANK_SPEND_GIT_SHA`, so a child's rows land in the parent's ledger with the parent's labels.

- Requires `hank-model-authority>=1.7,<2` (the spend ledger and settings modules).

- `CodeExecutionConfig.register_kernel` defaults to `True`, providing a session-sticky host interpreter without explicit registration. Sandboxed-only deployments must set `register_kernel=False`.

- `code_execute` returns a non-`None` trailing expression as a display bundle without requiring `display()`, and binds its value to `_`. Docker/kernel implicit output caps `text/plain` at 16 KiB including the truncation marker (which names `_` as the handle to the full value), copies serializable containers as `application/json` only when their encoding fits within 16 KiB and the representation is not truncated, and does not invoke rich representations. The kernel keeps `_` for the next cell; explicit `display()` is unchanged. Ordinary `print(...)` output remains on stdout.

- Docker/kernel results return full stdout/stderr text up to `max_output_bytes`, rather than only a 20-line tail. `stdout_tail` retains the last 20 lines; spill files retain the complete output.

- Granted code-callable tools are available directly as `hank.<tool>(**kwargs)` without prior search or describe, including deferred tools admissible through the session's `load_tools` owner. Calling a deferred tool activates it through that loader before dispatch.

- Tool-argument scope defaults: an omitted `research_file_id` defaults to the session's selected file only when the tool's schema requires it, or carries an alternate selector (`model_path` / `context_ref`) that is omitted; `ticker` is filled only when required and the effective file is the binding's own. A `run_agent` child with no research binding never inherits its parent's selection. A string argument is replaced only when it parses to the schema's array/object type; anything else reaches the tool unchanged. Granted tools and declared research doors reach `run_agent` children; a missing route refuses typed with its unsatisfied capabilities and a `list_skills` next call.

- Compaction and checklists: portable compaction anchors its size estimate to the last real streamed input tokens, records an empty provider summary as `summary_too_short` instead of ending the turn, places the root user deliverable first in the summary, and omits empty assistant/summary turns (Ollama and Ollama Cloud wire requests never carry `content=null`; native Anthropic compaction blocks are preserved). `todo(op="init")` from a nested skill nests its phases under the open root phases; any top-level skill replaces its own checklist when it re-plans. Compaction summary anchors are serialized as user turns for Ollama.

- Shutdown, cancellation and timeout write the turn's cost rows (`_close_snapshot_and_emit_usage` is shielded; running turns drain on lifespan teardown before `on_shutdown`).

- A deferred local tool absent from the active catalog names its pack and a `load_tools` next call; the deferred pack is read through `policy_imports.deferred_local_tool_pack`.

- Batch `web_fetch` extracts one source identity per URL.

- MCP client stdio watch tasks retire before shutdown takes the manager lock.

### Fixed

- `HankBridge.call()` takes its tool name positionally only, so a tool input named `operation` no longer collides with the bridge parameter (`hank.call("model_document", operation="inspect")`).

- Subprocess trailing-expression capture runs on the AST rather than slicing source, so form feeds, Unicode separators and non-ASCII columns no longer break or double-run a cell; loopback refusal matches `errno.ECONNREFUSED` only; a subprocess traceback no longer carries the cell source.

## 0.27.1 (2026-10-16)

### Fixed

- 0.27.0 required `hank_contracts.commercial_work.CommercialWorkStartError`, which is absent from every published `hank-contracts` release, so installs of 0.27.0 failed at import. The dependency floor is now `hank-contracts>=1.3,<2`, which provides the symbol. 0.27.0 is yanked; install 0.27.1.

## 0.27.0 (2026-10-16)

### Breaking

- `AnthropicCredentialPool` and `ANTHROPIC_CREDENTIAL_POOL` are removed from `providers.anthropic_oauth`, with the process-local cooldowns and first-usable selection they carried. Account selection is quota-aware: `select_anthropic_credential_source()` and `rotate_anthropic_credential_source()` lose their `pool=` argument and gain `model` / `session_id` (select) and `model` / `scope` / `reason` (rotate); `anthropic_credential_blocked_until(credential, *, model)` replaces `pool.blocked_until(key)`. Cooldowns, quota windows, probe backoff, policy and warm affinity live in a per-store `<store>.selection.json` sidecar (`providers/anthropic_quota.py`), keyed by locator (`AccountLocator`, opaque `acct_` id), so a private and an org record with the same identity no longer collapse; cooldowns are visible to every process sharing the store. A caller that imported the pool or passed `pool=` must drop it: `evals`, `risk_module` and `investment_tools` consumers migrate before adopting this release. `ProviderCredentialFailure` gains `limit_scope`, and an Anthropic concurrency 429 or 529 no longer parks an account.

- `AdmissionOwners` and `ContinuationOwners` no longer accept `placement` or `env_contract`. Admission derives placement and environment projection from the bind's `run_mode`; callers must stop supplying those fields.

- Custom dispatchers must implement `prepare_tool_call_async()` and `dispatch_prepared()`. The runner no longer falls back to direct dispatch when a dispatcher lacks the preparation contract.

### Added

- Quota-aware Anthropic account selection. `ModelProvider.prepare_credential(config, *, model, session_id)` (no-op by default) runs only at episode-starting client builds: the first request of a turn, the rebuild after a model-fallback hop, the reactive-compaction rebuild and the compaction summarizer. A same-model transient retry keeps its binding, and rotated material is not re-prepared. Affinity uses the durable conversation identity (`undo_token_lifetime.conversation_id`), so resume keeps warm affinity; sub-agents keep their own id. `AnthropicProvider` ranks the pool private-first, keeps one hour of warm affinity, then orders by reserve, an 85% short-window guard, measured quota before unknown, priority, and weekly then short-window drain. It probes stale accounts at `api.anthropic.com/api/oauth/usage` (direct route only, 2 s / 4 concurrent; a 401/403 marks telemetry unavailable for an hour and never parks inference) and ingests `anthropic-ratelimit-unified-*` headers on success and failure. A quota 429 parks its scope (shared or model family) until its reset; a concurrency 429 or 529 backs off without parking; any other 403 keeps `billing`. An automatic resolver-issued `credential_source` is an affinity hint, an exact one is honoured. Refresh keeps the store-wide `_store_lock` flock protocol used by published gateway versions, now with a bounded wait, held across reread → exchange → guarded write. New CLI: `auth policy anthropic --identity ACCOUNT [--user N|--store PATH] (--priority INT --reserve-pct FLOAT | --reset)` and `auth list anthropic --usage` (cached view only).

- Gateway-owned workbook undo lifetime (`UndoTokenLifetimeRegistry`, `<log_dir>/workbook-undo.sqlite3`): restore tokens stay active while an owning conversation holds them, without TTL or count eviction. `POST /workbook-undo/status` returns `unknown` / `consumed` / `active` / `terminal`; `POST /chat/close` and `DELETE /chat/conversations/{conversation}` explicitly retire the conversation. Forks share token holders; auth expiry alone does not end them.

- Child-scoped background controls: `run_agent(interrupt=<task_id>)` pauses one owned child without cancelling siblings; `run_agent(resume=<task_id>, additional_context=...)` continues its durable transcript. `TaskRegistry.interrupt()` and `interrupt_background_task()` distinguish `parent_interrupted` from `user_interrupted`; the interrupt acknowledgement is not settlement.

- Detached autonomous children park as `awaiting_approval` on a human ask. `AutonomousRegistry.continue_approval(approval_id=..., tenant_storage_id=...)` relaunches from the captured, signed call binding; the parent executes the decided call without granting the child access to its approval store. Continued results retain the transcript and deduplicate delivery by approval id.

- Approval decisions accept an optional `reason` through HTTP, transport and in-memory approval paths. `ToolApprovalDecidedEvent` carries `approval_id` / `decision_reason`, and a denial's tool result includes the user's reason.

- Offline `session_archive.archive_session()` / `ArchiveResult` and the CLI's `hank archive-session` export a self-contained session directory: transcripts, lineage-linked autonomous children, content-addressed prompts, dereferenced spills and a SHA-256 manifest. Missing or malformed inputs are warnings; the output directory must be new.

- `SessionUsageSummary.provider_model_usage` exposes per-provider/model/bind `ProviderModelUsage` buckets, including the `rate_table_version` that priced each hop. `UsageEvent` and `SessionUsageSummary` also carry an optional child-attempt `stage_id`.

- Code-exec provenance: `hank.input()`, `hank.derive(name, value, expression=..., inputs=...)` and `hank.carry()` retain selected inputs' issued `source_refs`; bridge replies and ledger entries carry them, and `summary()` reports derived values separately from sources. Returned dict/list subclasses carry lineage; unissued inputs produce `input_unsourced` findings.

- Read-only parent-session capability claims for `get_investment_run`, `list_investment_artifacts` and `get_investment_artifact`, without an active skill admission. `issue_investment_capability_claim()` accepts `skill=None` for these reads; mutations still require their admitted skill.

- Admitted children with a non-empty tool surface gain the `tool_result_read` companion for their own spilled results. A child advertises spill reads only when its dispatcher can execute them.

- `decision_record.build_decision_record()` and `run_pointer_from_context()` provide a store-independent decision envelope with an open actor/verdict vocabulary and available run join keys.

### Changed

- `agent_workflow_contracts` moves out of the gateway wheel into the separate `agent-workflow-contracts>=1,<2` dependency; Python import names and generated contract resources stay the same. Source-checkout consumers must include the new package root. The model-authority floor is `hank-model-authority>=1.6.1,<2`.

- `AuthConfig` separates `auth_mechanism` (`api_key` / `oauth_bearer` / `none`) from `entitlement_kind`; `from_dict()` preserves the raw round trip instead of injecting derived keys. Public placement helpers (`placement_for_channel()`, `evaluate_placement_eligibility()`, `filter_fallback_entries_for_placement()`) distinguish local use from `hosted_external` (currently web): hosted execution excludes local daemons and personal subscription seats, while commercial BYOK and org/platform seats retain their own billing identities.

- Anthropic resolution includes user-store API keys and materializes an API-key pool member as an API key, not a bearer token. Muse subscriptions in the org store are operator-personal service/metered seats, not the requesting user's consumer subscription.

- Admission records the role selected by the bind in `selection_provenance`. `autonomous` / `cron` use `local_stub` placement and the autonomous environment projection; `interactive` / `batch` / `fleet` remain in-process.

- `run_agent` reuses matching successful children only within the current spawning runner, after admission, keyed by objective, handles, role, effort and resolved research inputs. A foreground concurrent duplicate waits for the same completion; a background duplicate receives its running acknowledgement. Failed, killed or interrupted children spawn fresh on retry.

- Changed-argument prepared-BusinessModel retries replace only an unclaimed PENDING plan. The predecessor approval is expired through the approval transition owner with `decision_reason="superseded by <approval_id>"`; authorized, claimed or completed plans cannot be overwritten, and denied/expired originals retain their authorization error.

- `ContainmentSettings.compaction_trigger_pct` defaults to 25% instead of 80% (about 250k tokens for a 1M window), retaining the configured token floor and `HANK_COMPACTION_TRIGGER_PCT` override. `run_autonomous()` / `run_autonomous_sync()` accept an optional `compaction_trigger`.

- Autonomous manifests fold declared tool surfaces by union: visible names determine the union count when complete, otherwise the maximum declared count is retained; a missing `allowed_tools` ceiling stays absent, and a later legacy declaration cannot leave an incomplete name set marked complete.

- The seven research context/compare doors can bind authenticated local handlers, including when loaded by autonomous agents, without changing their callable names or arguments. Forecast context returns a compact navigation index and invalid-key recovery with `valid_keys` / `next_call`. Source-identity extraction uses the producer's declared descriptor kind; `get_concept`, `get_statement` and `get_financials` gain citation readers.

- Tool cards omit the internal `_workbook` session UUID, render concept/skill identifiers as readable titles, and supply labels for additional research, memory and FMS tools.

- `CommercialWorkStartError` is owned by `hank_contracts.commercial_work`; the top-level gateway export resolves to that class. It is no longer listed in `commercial_work_start.__all__`.

### Fixed

- Fallback hops select a placement-eligible account from the pool rather than binding an ineligible first member and skipping the route. The bound credential's actual entitlement governs selection, including direct and generation-bound one-candidate pools; a fully parked eligible pool remains distinguishable from `placement_ineligible`.

- Per-hop cost rows retain the pricing table version used for that hop. Sequential and resumed children get separate attempt-scoped cost rows instead of overwriting `sub0` siblings; `session.cached_usage` keeps the dispatch-tree total while summary callbacks remain per-run. `send_prompt()` completion records name the credential bind that actually served after rotation.

- Anthropic refresh fallback credentials are marked prepared only after refresh preflight, so an all-blocked fallback still refreshes before use. Current-generation reads do not wait behind a refresh exchange, and preparation preserves the requested placement.

- Anthropic quota updates never overwrite an unreadable selection sidecar; policy writes report the failure. Per-account `claim_usage_probe()` / `UsageProbeState.in_progress_until` prevent duplicate parent/child probes, freshness follows the jittered probe deadline, and exported `window_exhausted()` / `claim_scope()` keep exhaustion and model-family scope consistent. Overflowing telemetry numbers are ignored.

- Ollama Cloud monthly-quota bodies classify as billing again; a monthly-limit / add-credits 429 without `Retry-After` parks the credential for 24 hours instead of the short default.

- Kimi Code materialization preserves both OAuth and API-key store paths for later rotation. Chat-completions adapters admit `effort="none"` for off-only reasoning models, including adapters without `get_model_info()`.

- Explicit `/chat/init` `model_preset` outranks a saved driver preference. Assistant-tail continuations append a durable user nudge before an Anthropic request; excluded tools do not receive request-1 deferral framing.

- `run_agent` registration failures release unstarted spawn claims, including shielded setup failures; background completion honors the child's `parent_result_policy`, and terminal interruption events use the closure decision's recorded reason. A late handler cannot overwrite a task that has already settled COMPLETED, FAILED or KILLED.

- Detached approval continuations claim the executable attempt after spawn and before credential handoff. A failed launch leaves the call retryable; unknown execution outcomes remain `execution_outcome_unknown`, never a fabricated completion or same-call retry.

- `run_agent`'s schema no longer uses a top-level `oneOf`; an unconfigured resume handler returns `invalid_input` instead of raising `StopIteration`. Approval payload objects without `reason` remain supported.

- Undo result observation unwraps `_runner` / `_inner` wrappers and chains the existing result hook. Explicit close cancels active turns, denies parked approvals with `conversation_closed`, revokes their grants, and prevents cold resume or fork from a closed conversation; token-recording failures warn without breaking the tool result.

- Interactive `invoke_skill` rotates the runner's skill-run identity, and `run_agent` children inherit the parent's source-registry scope so parent-issued source handles remain resolvable.

- Compaction retains noop `verdict_echo` findings, warnings, explicit nulls, empty containers, `argument_skeleton` and `next_call`. Navigation indexes preserve keys/items through projection; an oversized list degrades to a marked prefix with an elision count instead of an omission stub.

- Uncoded owner failures (`planned_write_planning_failed` / `local_tool_failed`) report `retryable=false` and `tool_call_id` without manufacturing a same-call `next_call`; named-field and owner-supplied repair calls are retained.

- Autonomous children receive `CANVAS_BUILD_DIR` / `CANVAS_NODE_BINARY`. `GATEWAY_SSL_VERIFY` is classified as tool environment so declared sibling MCP servers can receive it from their own dotenv.

- MCP stdio shutdown retires watch tasks before taking the manager lock, avoiding the shutdown/replacement deadlock. On Darwin, `killpg` EPERM for an all-zombie group is treated as no live member rather than a cleanup failure.

## 0.26.0 (2026-10-15)

### Breaking

- `resolve_auth_config()` no longer reads Anthropic material from the process environment: `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_MODE` are ignored, the `read_env_auth_mode` parameter is removed, and an Anthropic record missing from args and `auth_config` resolves from the gateway credential pool only (its error messages now say to enroll an account or pass `api_key=`/`auth_token=`).

- Anthropic `agent auth login` returns to the console-callback paste flow. `anthropic_authorize_url()` is removed from `providers.anthropic_oauth`; `start_anthropic_login()` (new, with `generate_pkce()` and `ANTHROPIC_OAUTH_REDIRECT_URI`) builds the request; `AnthropicLoginRequest` carries `authorize_url` instead of `redirect_uri`; `complete_anthropic_login(request, pasted, ...)` takes the pasted `code#state`/callback URL, and the CLI prompts for it (`--no-browser` skips opening the browser). The loopback listener flow is gone because claude.ai refused its redirect.

- `AnthropicCredentialPool` is now a `ProviderCredentialPool` subclass and the Anthropic pool admits API keys as members: `ANTHROPIC_API_KEY` is registered only by the gateway materializer (`get_anthropic_config`), carried as the secret-free `deployment_api_key_source` generation ref (`ANTHROPIC_DEPLOYMENT_API_KEY_FIELD`), and ranked after the user's own enrolled accounts and before env setup tokens and org accounts. The "OAuth pool never admits API billing credentials" (`incompatible_source`) refusals are removed; rotation returns the replacement's `auth_mode` and material, and an API key's billing denial rotates to the seats; `merge_refreshed_auth_config` treats `auth_mode` and the provider pool fields (`project_id`, `account_identity`, `auth_store_path`, `auth_user_scope`, `credential_source`, `refresh_token`, `token_expires_at`) as credential material, not bound values. `ANTHROPIC_API_KEY` leaves `ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES`, so child processes no longer receive it.

- `SessionUsageSummary` (and billing rows) gain `unit_kind` (default `"none"`), `unit_id` and `cost_known`; unpriced routes (`google`, `google_antigravity`, `muse`, `ollama`, `ollama_cloud`; routes `google.antigravity`, `google.public`, …) now report `cost_known=False` instead of a priced zero.

- `claim-contract-v1/commercial-work-authorization.schema.json` is re-vendored from `CommercialWorkAuthorizationV3` (title `CommercialWorkAuthorizationV3`; integer bound written `exclusiveMinimum: 0` for `minimum: 1`; required list reordered) and `commercial-contract-digests-v1.json` carries the new schema digest `27437a3c…`; a consumer pinning the old digest must update.

### Added

- Multi-account credential pool for every file-backed provider: `providers/credential_pool.py` (`ProviderCredentialPool`, `load_pool_accounts`, `upsert_pool_account`, `remove_pool_account`, `rotate_provider_credential`, `register_provider_pool_hooks`, store locks and path resolvers) owns the shared `{"version": 1, "accounts": [...]}` store envelope, transparent migration of legacy single-record stores on next write, `user_scope` → org ordering, cooldown parking and mid-run rotation. `google_antigravity`, `google`, `copilot`, `muse`, `xai`, `ollama_cloud` and the API-key store delegate store I/O to it; `agent auth login` appends seats (same identity updates in place) and OAuth callbacks with a missing or mismatched `state` are rejected.

- `agent auth list` / `remove` accept every pool provider (previously `anthropic` only); `agent auth status` / `logout` / `list` / `remove` take `--api-key` to target the API-key store and `logout` takes `--account` to remove one seat; secrets are never printed.

- `kimi_code` provider (`KimiCodeProvider`, route `kimi.code` at `https://api.kimi.com/coding/v1`, `providers/kimi_code_oauth.py` device-code OAuth, `KimiCodeLoginFlow`, `agent auth login kimi-code [--api-key]`) with its seats in `$USER_DATA_DIR/kimi_code/oauth.json` (per-user under `users/<risk_user_id>/`); the rotating OAuth grant refreshes under the store lockfile and skips the POST when another process already refreshed.

- Hosted user runtimes: `user_runtime_credentials` (edge-minted bundle; the runtime admits one user and signs with a derived claim key), `runtime_placement` (`runtime_host.sqlite3` placements, local-process backend, per-placement state roots and log), `runtime_placement_agentcore` (AgentCore microVM backend with STS credentials narrowed to `users/<id>/*`), and `runtime_tunnel` (session WebSocket; frames over 60 KB fragmented, paced to 200 frames/s, a started message is sent whole, one cancelled before its first frame is dropped). Running runtimes re-mint when the org claim key rotates or the authenticated identity changes; desk sync now mirrors the user's non-database files with the databases. The AgentCore SDK (`boto3`, `websockets>=15`) sits behind the new `agentcore` extra.

- Each delegated sub-agent writes its own cost row (see the existing per-run `on_session_summary` bullet); the agent declares the unit through a session-state `declare_unit(outcome_id)` tool, recorded on the root's aggregator and written to `chat_costs` as `unit_kind`/`unit_id` (any string is recorded, never refused).

- `skills`: `result_requires_persist` (authored persist expectation) is projected onto `AgentOperationSnapshot` and the workflow-contract schema; omitted from dumps at its default so recorded digests replay.

- The autonomous run manifest (`bg_<id>.task.json`) records the child's launch tool surface (`active_servers`, `allowed_mcp_tools_by_server`, `allowed_tools`, `visible_tool_count`) from a new non-wire `tool_surface_declared` event; old manifests rehydrate with the fields null.

- `HANK_MODEL_PRESET` (default model-selection preset) and `HANK_LOCAL_FALLBACK_ENABLED` join the autonomous-child projected environment, as do `INVESTMENT_TOOLS_PYTHON`, `EDGAR_UPDATER_PYTHON`, `INVESTMENT_TOOLS_STATE_DIR`, `GSHEETS_MCP_EXECUTABLE` and `INVESTMENT_CAPABILITY_CLAIM_ED25519_PUBLIC_KEY` (paths and a verify-only key; no credential).

- `/chat/subscribe` after the turn's grace clear replays the finished log (`GatewaySession.last_completed_turn`) instead of 404 "No active turn".

- Explicit session state for prompt caching: `GatewaySession.request_tool_prefix` (`RequestToolPrefix`) and `last_turn_context_message`; `ChatRequest.turn_context_message` carries Excel client context.

### Changed

- Excel client context moves from the static system prompt to the user message, attached only when it differs from the previous turn, so the cached system prefix is no longer rewritten.

- Anthropic requests keep a session-scoped prefix-stable tool array: later tools are sent `defer_loading` and surfaced by `tool_reference` blocks on the exposing `tool_result` (which carries only those blocks; its own result follows in the same user message); a tool is deferred only when visible history references it, request 1 carries real deferral framing, and a request with no prior assistant message re-anchors. System-prompt tool sections render from the session's starting surface; `session_recap` replay is a compact deterministic projection.

- Credential rotations onto a new generation and `model_fallback` hops wait 0 s (only a retry of the same credential backs off), a watchdog stall that exhausts its retry budget takes the `provider_outage` chain hop, `rebind_model_fallback` fills `skipped_out` and the evaluated candidates and refusal codes are logged when no hop exists, and fallback hops/rotation cover every pooled provider. Anthropic 400 "usage limits" is classified `billing` with the parsed "regain access on …" UTC reset parking the key.

- Both Gemini adapters (public API key and Code Assist) share one tool-schema reducer, `providers/google_tool_schema.py`: it drops `patternProperties`, `additionalProperties`, `propertyNames`, `if/then/else`, `not`, `contains`, `multipleOf` and the other draft-7 keywords the Schema proto lacks, and defaults a missing array `items` to `string`.

- `run_agent`'s eager tool description lists operations as `namespace/name@version` plus the one-line description (no sha256 digests; the schema still requires the digest) and points to `list_skills`; the `<untrusted-child-results>` reminder attaches only when `run_agent` is advertised or a child notification is queued.

- `skill_result_captured` settles on context-door (`get_*_context`) refusals as well as FMS doors, and a writer child with declared `result_requires_persist` that persisted nothing settles `blocked`/`no_gate_produced` instead of success; classification on the durable-settlement path reads the doors that answered.

- A resumable pipeline stage that exhausts its turns parks (`interrupted`/`turns_exhausted`) and is continued once through `TaskRegistry.continue_task`; `execution_settlement` is now public in `sub_agent_narrative_result`.

- Leaf model calls from `code_execute` bill through the runner's commercial usage producer with the real billing identity; nested bridge dispatch inherits the enclosing call's skill run, step and workspace and forwards only the `dispatch_prepared` contract fields.

- FMS local handlers declare `__gateway_authoritative_input_validation__`, so the schema gate defers to their own validation and errors carry the filled example and `next_call`; model-visible tool examples and hints use `<TICKER>`/`<ACCESSION>` or the call's own ticker rather than a real issuer.

- Anthropic replay drops a foreign model's `thoughtSignature` from `tool_use`.

- `on_session_summary` fires once per session run, not once per request: each delegated sub-agent (spawned or resumed under the parent's own aggregator) delivers its own `SessionUsageSummary` — `session_id` `sub<N>:<root session id>`, its own model, provider, tokens, cost and turns, the root's `unit_kind` / `unit_id` — through the hook the root uses. The root's summary counts the root run alone; `session_recap.usage` and the commercial usage reconciliation still read the whole dispatch tree's total (`_UsageAggregator.fleet_snapshot()`). A child's `declare_unit` records on the root's aggregator.

- The tool loop appends one `context_composition` event per provider request;
  `session_recap` folds its `context_chars.*`, `context_tools.*` and
  `context_skills.invoked` fields into `tool_calls_summary.measurements`
  (peak per name; the `invoked` counts are cumulative). Measurement only.

### Fixed

- Anthropic 400 "Extra inputs are not permitted" on cross-provider replay; 400 on mixed tool_result content.
- Mid-stream in-band `INVALID_ARGUMENT` abort from Cloud Code Assist after streamed progress is a dropped attempt and retries within budget; a first-event error stays non-retryable.
- An attached child's `interrupted` is mirrored onto the live event log, so an exhausted child settles `turns_exhausted` → PARKED, not `runtime_error`; committed interruptions project on the owning event loop.
- `TaskRegistry`: discarding an uncommitted successor restores the source's routing.
- `send_telegram` splits at 4096 characters and autonomous run summaries are delivered whole (no 1200-char truncation).
- Autonomous runs: events file is created only after the durable starting manifest, orphans cleaned up; a successful stream terminal is rewritten to error when the skill result failed; `clean_detach_reason="error"` on stream failure.
- `prepare_model_build`/`build` failures record `prepare_failed`/`build_failed` instead of leaving the attempt live; `check_model` next_call names revisable driver keys; nested `prepare_model_build` carries `skill_run_id`.
- Pool/credential hardening: non-blocking pool read lock (no event-loop stall behind an async xAI refresh), xAI lockfile unified, quarantined seat no longer contaminates siblings, request-scoped credentials never parked, custom-store rotation stays within its accounts, whole-store removal takes the write lock, Muse `--api-key` status/logout target the API-key store, kimi-code CLI list/remove target `oauth.json`/`credentials.json`, `kimi_code` joins the dual-store family.
- Cost records: child stage rows isolated, `cache_hit_ratio` fixed, `cost_known` tracked, operator-byok rate-version overwrite removed.
- `GOOGLE_AUTH_STORE_PATH` API-key collision in login flows.

## 0.25.0 (2026-10-11)

### Breaking

- `send_prompt()` / `send_prompt_sync()` take a required keyword-only
  `completion_record_root: Path | None`. A path appends one `completion_record`
  v1 row per provider attempt (`capture_level="stream"`: the request params, the
  provider's raw content blocks, model identity, `CapabilityBind`, usage and
  outcome) under `<root>/<YYYY-MM-DD>.jsonl`; `None` states the call is not
  captured. The returned text is unchanged and a write failure is logged
  (`completion_record_write_failed`), never raised. New
  `agent_gateway.completion_record` and the packaged
  `contracts/completion-record-v1` schema own the row format.

- Pipeline stage refs and a named child's declared refs move as granted
  content handles. `declared_ref_lines` is deleted.
  `agent_gateway.stage_ref_handles` admits each handle and renders the same
  `key=<json>` lines from the producer's durable bag. `read_admitted_result_content`
  is the durable read that admission already authorized.


- `RunOutput.max_tokens_reached` is removed, and `run_output_exit_code` /
  `run_output_outcome` no longer return `4` / `"max_tokens"`: a provider
  length stop is not a run outcome. `build_state_payload` no longer writes
  `max_tokens_reached`, and `format_run_summary` has no "max tokens reached"
  status. Each `assistant_message` with `stop_reason: "max_tokens"` counts
  toward `max_tokens_stops` (`MAX_TOKENS_STOPS_MEASUREMENT`) in
  `session_recap.tool_calls_summary.measurements` and `fold_run_measurements`.
  The never-produced `max_tokens_reached` event is no longer read.

- Every containment bound is one setting of `ContainmentSettings`
  (`agent_gateway.containment_settings`), resolved once at process start by
  `resolve_containment_settings(environ)` from `HANK_MAX_SPAWN_DEPTH`,
  `HANK_SOFT_TURN_BUDGET`,
  `HANK_SOFT_BUDGET_FINAL_FACTOR`, `HANK_SOFT_BUDGET_GRACE_TURNS`,
  `HANK_CHILD_SILENCE_TIMEOUT_SECONDS`, `HANK_MODEL_CONTEXT_LIMIT`,
  `HANK_CONTEXT_WARNING_PCT`, `HANK_CONTEXT_PRESSURE_REMINDER_PCT`,
  `HANK_CONTEXT_PRESSURE_REMINDER_STEP_PCT` and `HANK_COMPACTION_TRIGGER_PCT`
  (`max_concurrent_children` has no env name: no concurrency override returns);
  defaults are the ruled values (depth 2, six children, the soft ladder's
  100/100/10 table, 1.5x and two grace requests, 600 s child silence, 200000
  tokens, 80/60/10/80 percent). Any unreadable or out-of-range value, `HANK_MAX_SPAWN_DEPTH`
  included, logs one warning naming the setting, env name and value and keeps
  its default (admission's `int()` of the depth used to raise at spawn time;
  it no longer refuses), as an
  unreadable `HANK_SOFT_TURN_BUDGET` always did.
  `AdmissionOwners` requires `containment` (admission no longer reads
  `HANK_MAX_SPAWN_DEPTH` itself). `AgentRunner(containment=...)` replaces
  `max_concurrent_sub_agents`, and child runners and learning forks inherit the
  parent's object; `run_autonomous(containment=None)` replaces
  `max_concurrent_sub_agents` and resolves from `os.environ` when `None`.
  `HANK_CHILD_SILENCE_TIMEOUT_SECONDS=0` disables the hung-child guard. The
  autonomous child's launch projection carries every containment env name, so
  a child process resolves its parent's values (it previously did not receive
  `HANK_MAX_SPAWN_DEPTH`). Removed: `runner.DEFAULT_MAX_BACKGROUND_TASKS`,
  `runner_sub_agents.SUB_AGENT_ACTIVITY_GAP`, `runner_soft_budget`'s
  `SOFT_TURN_BUDGET`, `SOFT_BUDGET_FINAL_FACTOR`, `SOFT_BUDGET_GRACE_TURNS`,
  `SOFT_TURN_BUDGET_ENV`, `configured_soft_turn_budget()` and
  `resolve_soft_turn_budget()` (use `ContainmentSettings.soft_turn_threshold(kind)`;
  `SoftBudgetLadder` takes `final_factor` and `grace_turns`), and
  `runner_limits`' `MODEL_CONTEXT_LIMIT`, `CONTEXT_WARNING_PCT`,
  `CONTEXT_PRESSURE_REMINDER_PCT`, `CONTEXT_PRESSURE_REMINDER_STEP_PCT` and
  `COMPACTION_TRIGGER_PCT`; `model_context_window()` and
  `effective_compaction_trigger()` take the settings, and
  `context_pressure_reminder_decision()` requires `initial_threshold_pct` and
  `step_pct`.

- A background `code_execute` cell's result is the bounded model projection a
  foreground cell gets (base64 stripped, spilled through the runner's sink,
  compacted under the registry's inline limit) and settles through
  `on_tool_result` under the launching call when its job completes.
  `FrameReader.aclose()` kills the open cells' own background jobs before
  closing them; `cleanup_code_execution` no longer looks up a runner.
  `compact_model_tool_result_entry` and `AgentRunner._compact_model_tool_result_entry`
  take an optional `max_chars`. `code_execution_factory` callables are called
  as `factory(session, job_runner=...)`.

- `ToolDispatcher` no longer accepts `should_avoid_permission_prompts` or `on_headless_ask`, and `HeadlessAskCallback` is removed (GP47, 2026-10-09: background, delegated and resumed runs park on a human ask). `run_approval_lifecycle` drops `deny_user_prompt`, `automatic_approval_reason` and `automatic_denial_reason`. A human ask on a ledger route parks (`ApprovalPark`). With no route and no `request_approval` callback it returns `approval_required`. Nothing emits `headless_auto_deny` or `headless_hook_approved` any more; both stay in `ApprovalDecisionSource` and the event adapter so recorded logs parse.
- `ForkTaskRegistry.submit()` requires the keyword-only `on_settled` (a `Callable[[str], None]` or `None`), called with the fork id after a succeeded admission settles; the registry no longer reads `on_admission_settled` off the handoff. `submit()` now calls the spawn callable synchronously, after the admission is marked started and before the task is created, and a spawn exception abandons the admission and propagates. `ForkSpawn` returns `Awaitable[TaskEntry]` instead of an awaitable cost.
- `spawn_learning_fork(fork_id, work_item)` is a synchronous factory returning `Awaitable[TaskEntry]`. It admits a new `learning-fork` job through `admit()` with its own grant `tool-grant:<fork_id>`, whose routes are the parent's (a root parent's turn wire tools minus the turn's withheld tools, or a child parent's admitted grant) except that `run_agent` is omitted at the `HANK_MAX_SPAWN_DEPTH` tier; an admission refusal raises `RuntimeError`. The job is registered in the parent's task registry under `fork_id` and runs as its own top-level `GatewaySession` (session id `fork_id`) on its own journal, with that entry as the runner's admitted self task. Its bind is the `node.fork` bind the capability resolver selects from the parent's bind.
- `learning_fork_result_provenance()` is removed; a learning fork's provenance is its admitted task's. The private `_bind_learning_fork_execution` relabel and the fixed `_LEARNING_FORK_OPERATION` ref are removed with it.
- `LearningForkConfig` requires `operation_snapshot_builder` (directive, required capabilities, workspace scope → `AgentOperationSnapshot`) and `child_session_log_builder` (child `GatewaySession` → `AgentSessionLog`).
- `LearningForkConfig` requires `fork_journal_reader` (fork id → that fork's own `AgentSessionLog` opened read-only, or `None` when it has none). The fork id alone keys the lookup: a mapped user's journal is named for `user_id` while the ledger owner is `owner_user_id`, and reconciliation reads every dead owner's rows whichever session creates the runtime, so neither the reconciling session's owner, channel nor API key decides it.
- `ForkLedger.reconcile_startup()` requires the keyword-only `fork_journal` (fork id → `AgentSessionLog | None`). A dead instance's `started` admission whose fork's latest attempt in its own journal is a committed `awaiting_approval` park moves to the reconciling instance, so the fork's Continue settles it through the ordinary owner-checked `settle_admission`; every other dead `reserved`/`started` admission is abandoned at its reservation, as before. The park is read from the journal's committed prefix: a torn trailing line a dead writer left is skipped, as that writer's recovery would truncate it. The return value still counts released receipt claims and abandoned admissions.
- `ToolDispatcher.fork_child()` and the `AgentRunnerDispatcher.fork_child` Protocol member require the keyword-only `identity` (`DispatchIdentity | None`), `session` (`GatewaySession | None`) and `approval_route` (`ApprovalRoute | None`); a non-`None` identity makes the clone dispatch under that identity, session and approval route instead of the parent's. The clone keeps the parent dispatcher's credential mode (`credentials_resolver_active`) whatever the identity carries, so a fork of a strict parent refuses an MCP meta-inject call with no resolvable user id as its parent does.
- `spawn_fork_agent()` is a plain function returning the run coroutine. It requires `task_entry` (no longer optional) and the keyword-only `sub_session`, `identity`, `approval_route` and `bind_job_runner`; `event_log_observer` and `independent_accounting` are removed.
- `ApprovalLifecycleStore` implementations must provide `park_executable_binding()` (same keyword arguments as `record_executable_binding()`, returning the nonce the park publishes) in place of `record_executable_binding()`; the native approval lifecycle writes its binding through it. `SQLiteApprovalStore.park_executable_binding()` records a first park's nonce and lets a re-park reuse the durable identity: a call already bound keeps its nonce, an undecided approval whose bound call never executed moves (with its request's `tool_call_id`) to the call now pending, and a call bound to a denied or expired, never-executed approval is bound to the new approval.
- `run_autonomous` no longer accepts `skill_local_tool_ceiling` or `skill_mcp_tool_ceiling` (DO54, 2026-10-09: a skill's declared needs union the granted tools; they are never an exclusive ceiling). The dispatcher's MCP allowlist is `None` and every supplied local handler and connected MCP tool is offered; tenant and role policy still decide each call. A named top-level skill no longer needs an approval policy carrying a 64-hex `policy_bundle_hash` (DO55): the run context carries the session policy's `policy_bundle_hash`, or `"unknown"` when the session has no policy.
- `tool_dispatch_declarations` no longer carries any per-tool dispatch semantics (GP54, 2026-10-09): `tool_dispatch_semantics_overrides()`, `tool_dispatch_semantics_for()`, `build_tool_dispatch_declarations()` and `tool_dispatch_declarations()` read the bound server policy module's `get_dispatch_semantics_overrides()` (exact `RegisteredToolIdentity` → `ToolDispatchSemantics`), and with no policy bound they declare nothing, so every route reads `DEFAULT_TOOL_DISPATCH_SEMANTICS`. Each registration owner declares the idempotence, success signal and source-identity descriptors of its own tools; the hand-written exact-identity table is removed.
- A `code_execute(background=true)` cell is a `code` job on the owning runner's `TaskRegistry`, inspected, waited on and killed through the registry (task notifications, `get_background_result`, `AgentRunner.cancel_background_task`). `build_code_execution(session, config, *, job_runner=None)` takes `job_runner`, a callable answering the owning `AgentRunner` (or `None`) at call time; with no runner a background cell returns `code_execution_unavailable`. Removed: the `code_execute_status` tool and `make_code_execute_status_tool_def()`, `GatewaySession.background_tasks`, and `BackgroundTask`/`OutputRingBuffer` (`agent_gateway.code_execution._background`). `cleanup_code_execution(session)` kills and awaits the running `code` jobs of the session's live turn runner (`session.active_turn.runtime_owner`) before it releases interpreters and removes the work directory.
- A registry job outlives the turn that started it, and an exhausted resumable child parks instead of failing. `TaskState` gains `IDLE` and `PARKED` (neither terminal); a resumable child whose soft ladder aborts settles `interrupted` with terminal reason `turns_exhausted` (`PARK_TERMINAL_REASONS` also admits `share_spent`), which `task_state_for_result` maps to `PARKED`. `TaskRegistry` adds `park()`, `revive_to_running()`, `continue_task()` and `restore_committed_park()` (journal replay rebuilds a committed park as `PARKED` only when its `task_result` is present). A park notifies the parent through the runner's notification listener. The turn-end shutdown of running children and the background-success fence over running children are removed: a parent turn ends while its children run. `resume_background_agent` answers a source that is neither parked nor interrupted with `not_resumable_state` (was `not_interrupted`; the runner lifecycle's own `not_interrupted` code is unchanged).

### Added

- `LogicalTaskRef` gains `PipelineStageTaskRef` (`kind="pipeline_stage"`:
  `pipeline_id`, `stage_id`, `operation`). A pipeline stage attempt is
  published by `agent_gateway.child_completion.publish_child_completion`, the
  same owner a foreground delegation uses, against the stage's existing
  registry entry.

- `hank.completion` and `hank.judge` are registration-generated bridge operations
  on the cell's `HankBridge` client, lowered through `FrameReader` to leaf model-call
  operations (`ModelCallOperation`) in `capability_execution.py` that own execution
  class and rubric schema. A cell passes a registered operation name, never a raw slot
  id or `select_bind`. Under proposal D13 each leaf call registers as a P4 job on the
  runner's `TaskRegistry` and returns a task id readable by `hank.wait` (or cancellable
  via `registry.kill`). Pre-registered operations: `general_completion`, `citation_review`,
  `verification`.

- `ChatInitResponse` and `ControlSessionResponse` carry `unknown_model_entitled_capabilities` (sorted list, empty by default): the model-entitled capabilities the resolver supplied that name no registered capability. They still grant nothing.
- `POST /api/control/runs/{id}/messages` on an autonomous run that is not active but is resumable (failed, interrupted or cancelled skill run) starts the linked resume with the message as the operator instruction and returns the resumed run (`delivery_status: "delivered"`); a settled, non-resumable run still answers 409.
- `merge_refreshed_auth_config` no longer raises on model-selection fields or on a refreshed `provider`, `auth_mode` or `max_tokens`: selection copies are dropped and the bound values overwrite.
- `AgentRunner` accepts optional `admitted_self_task` (`TaskEntry`) and `admitted_self_prior_evidence` (`SubAgentResultEvidence`). The runner durably registers its own admitted job (or adopts the journal's reconstruction of it) before tools run, excludes it from the background-success fence over pending child tasks, publishes no agent completion for it, and settles it from its own events and journal before releasing the writer lease, merging the prior evidence so usage stays cumulative; a park settles it as a nonfinal `awaiting_approval` result.
- `ForkTaskRegistry.settle_task(*, entry, on_settled)` settles a final canonical learning-fork result: `succeeded` settles the admission at `observation.usage.cost_usd` and calls `on_settled`, any other final status abandons it, and `awaiting_approval` leaves the admission and its handoff open for the continuation's settlement.
- `GatewaySession.learning_fork_operation_catalog` holds the session's root operation catalog, whose callable operations a root learning fork is offered as children.
- `ordinary_admitted_task_factory` is public (previously `_ordinary_admitted_task_factory`).
- `learning_fork_host_runner(parent, journal, *, fork_id)` rebuilds a learning fork's runner on its own journal for a Continue of a call the fork parked: from the fork's `AdmittedTask` as `journal` registered it (frozen bind, admitted context, grant, provider tool definitions) and the owning session's restored runner's process wiring, as `spawn_learning_fork` built it, with no root turn. The fork's bind is reauthorized on its exact frozen credential generation through `materialize_frozen_bind`, as an ordinary child's resume is, so a fork parked under one Anthropic generation continues on it after the owning session moved to another; a generation that can no longer be read, or that the owning session's ownership facts no longer admit, raises `CapabilityResolutionError` (`credential_unavailable`). The runner's session resumes onto the journal's file, and its dispatcher keeps the owning dispatcher's credential mode. Returns `None` when `journal` holds no registration of `fork_id`.
- `materialize_frozen_bind(resolver, bind, *, user_scope, base_config)` reauthorizes a durable bind on its exact frozen credential: an Anthropic generation-ref bind is offered its own generation's material under the resolver's current ownership facts (`with_frozen_credential`), and an unreadable generation is `CapabilityResolutionError` `credential_unavailable`. The resume of an admitted child and the learning-fork host both materialize through it.
- `session_workspace_id(session_id)` builds the `session:<id>` workspace grant id an ordinary admitted task carries when admitted beneath a chat session, and `session_of_workspace(workspace_id)` reads the session back, raising `ValueError` for any other workspace.

### Changed

- `ForkRequestHandoff` accepts any admitted parent `CapabilityBind`; it no longer requires the `session.driver` bind.
- A learning fork's owner receipt (the next-turn "Self-learning fork completed" note) names the turns the fork ran: `N memory note(s) written in T turn(s)`.
- A run whose tool call raises `ApprovalPark` closes as `awaiting_approval`: `stream_complete` carries `terminal_disposition="awaiting_approval"` with `job_id`, `approval_id`, `original_tool_call_id` (and `root_turn_id` when present), the detach reason is `awaiting_approval`, the parked call gets no `tool_call_complete`, and a cleanly parked run does not shut down its background tasks. A top-level named skill stays open with no result receipt or completion effect, and journal recovery retains an attempt parked by its committed recap/detach pair instead of reconciling it as an orphan.
- An ordinary, resumed or fork child whose run parks returns a nonfinal `awaiting_approval` `TaskResult` (reason `approval:<approval_id> call:<tool_call_id>`, usage cumulative over prior evidence on resume) and keeps its task-registry owner open.
- Chat turn state reports `approval_pending` for a turn whose terminal disposition is `awaiting_approval`, instead of `failed`.
- `ToolDispatcher` durable exact-write authorization propagates `ApprovalPark` rather than recording it as an authorization failure.
- `reconstruct_child_run_lineage()` and `reconstruct_messages_for_task()` reconstruct a task registered on its own journal by the writer runner whose session is the task (a learning fork's self task): the attempt is that runner's writer events between the registration and its `task_completed`, and the `user_message`/`assistant_message` events that runner journaled before registering form the attempt's initial context, carried on the new `ChildRunSegment.initial_context` (empty for a child registered in its parent's journal, whose reconstruction is unchanged).
- A runner with an `admitted_self_task` that starts from `resume_initial_messages` (a learning fork) journals that conversation on its own journal when it first registers the task: every message but the last before its `task_registered` (a user message as `user_message`, an assistant message as `assistant_message` with its content blocks, `model`, `provider` and `stop_reason`, and empty usage; an inherited `tool_result` stays in its user message, with no `tool_call_complete`), then the last as the `user_message` the run starts with. A run that adopts the journal's registration journals nothing again. `build_assistant_message_event()` accepts `model=None`.
- A durably routed native approval whose call has a recorded executable binding parks instead of waiting in the turn: `await_user_approval_via_pending_tools()` accepts a keyword-only `park` (`ApprovalPark | None`) that it raises after publishing the ask, and the lifecycle passes one for every bound call (`root_turn_id` from the executing root turn, `None` for a child), so the run closes `awaiting_approval` and the vote is delivered by the Continue hook. `run_approval_lifecycle()` results no longer carry `executable_nonce`; a call with no job or tenant context still waits on the live queue.

### Fixed

- Run closure publishes one live `interrupted` event on the owning asyncio loop
  only after the durable interruption and detach settle, before the terminal
  closes `EventLog`. Attached children retain `soft_budget_abort` on their live
  log so parent result classification parks a resumable child; closure failures
  publish the canonical error reason rather than a staged interruption reason.
- `TaskRegistry.find_on_roster(<agent name>)` no longer resolves a parked job that a resume successor has taken over, so a message by name reaches the live attempt and a fresh worker with the same name is not ambiguous. The superseded source keeps its own `parked` settlement and stays addressable by job id.
- A background task attached by several owners runs every owner's completion or park callback once, in attachment order, even when an earlier owner's callback raises.
- An approved or resumed successor's session id derives from the hosting runner's session, the id the runner registered the successor under, instead of the resume handler's construction-time parent session. They differ only when a learning fork's host runs the successor, whose own run is now attributed to its lineage segment.
- A native approval that parks again — a resumed BusinessModel request whose producer died while it was pending, or the same call id parking twice in one job — parks on its durable binding and re-presents the ask instead of failing with `planned_write_authorization_persistence_failed` or raising `ApprovalExecutableBindingError` (`nonce_mismatch` / `call_identity_mismatch`).
- `GET /control/approvals` lists a parked approval — a `pending_user` request whose executable binding is unclaimed, with no live `pending_tools` entry — to its tenant on the request's channel, or through a delegation grant, exactly as `POST /control/runs/:run_id/approvals/:approval_id` decides it. It is read through the new `SQLiteApprovalStore.list_parked_requests(tenant_storage_id)` and projected like a live row: no nonce, prepared input or binding operand.
- `ToolDispatcher.execute_approved_binding()` records the decision it executes or denies (`tool_approval_decided`, `decision_source` `durable_approved_binding` / `durable_approval_denied`) on the session's durable log as well as the live log, as the ask is recorded at the park; before, the decision reached only the Continue's live log, so no durable fold (session recap) held it. `tool_dispatcher_audit.emit_approval_decided()` returns the event it appended.
- A durable decision on a parked root call whose turn was admitted under an approval policy generation that is no longer current records no vote, runs no `on_resolve`, creates no grant and executes nothing; before, it recorded the vote and the continuation answered `policy_generation_changed` with no way to re-approve. The call is re-issued under the current generation through the new `SQLiteApprovalStore.reissue_parked_approval()`: a new approval and nonce for the same executable binding, linked from a new `approval_root_turns` row (the original turn row is unchanged), with the original request `expired` (its `decision_reason` names the successor). One transaction creates the successor and its turn row, moves the binding, expires the original and makes the successor pending, so a failure anywhere leaves the original pending and no successor. It returns `(successor, nonce, successor_turn_id, created)`; a concurrent decision that finds the original already re-issued gets that successor back with `created` false. The root hook still refuses to execute under another generation; when it answers `policy_generation_changed` for an approved, never-executed call (a vote recorded under the earlier generation), the decision route re-issues it the same way. `park_executable_binding()` accepts a keyword-only `policy_generation_ref` and, given one, supersedes an undecided or approved, unclaimed binding whose linked root turn was admitted under another generation in the same transaction. The root hook re-publishes the ask once, for the decision that created the successor (`RootContinueRequest.reissued_from`, built by the new `build_tool_approval_request_event()`), with one append to the job's durable log and no session restore, and the response's `continuation` carries `status: "policy_generation_changed"` and an `error` (`approval_policy_generation_mismatch`) whose `data.next_call` names `POST /control/runs/:run_id/approvals/:new_approval_id`. A repeat decision on the original approval answers 410 expired. A request whose binding moved to another approval no longer locates that approval's root-turn ref (decision lookup and root-turn lookup); it keeps the ref its own turn issued.
- A key/token a request carries (a bound Anthropic `auth_token` with no `credential_source`, or BYOK session material through `enroll_request_anthropic_credential`) registers under its own source, `request:anthropic:<kind>:<sha256 of the material>`, instead of the one shared `request:anthropic:<kind>` slot. Before, a second user's (or second session's) token retired the first's generation, so the first token's next resolve raised `AnthropicSourceError` `superseded`, permanently; now each token resolves its own generation. Existing records under the shared slot still resolve by their material.
- An Anthropic `resolve_anthropic_credentials()` with a bound `credential_source` is now the documented pure read: it reads its exact generation under a shared, read-only store lock, with no environment sync and no registration/retirement, and reports `superseded`/`removed`/`unobservable` for a changed/empty/absent env source without rewriting the store. Before, it always ran the environment sync first (`_sync_environment_tokens`) and rewrote the store, so the "exact lookup only reads" claim in `providers/README.md` and the authentication reference was false through the only public entry. Environment reconciliation now happens only on the pool path (the writers).
- Every environment-pool token's source is keyed by its own material's digest, `env:<name>:<sha256 of the token>`, for all three pool forms, not one shared `env:<name>` slot. Two processes that share the org store but carry different values for `ANTHROPIC_AUTH_TOKEN` (or `CLAUDE_CODE_OAUTH_TOKEN`) no longer retire each other's generation; a single-valued name retires its slot only when observed empty (an emptied env name still retires its slot), while `ANTHROPIC_AUTH_TOKENS` keeps array-membership reconciliation. Before, a second process's token superseded the first's and its bound run raised `AnthropicSourceError`.
- A read path that opens the Anthropic credential store read-only never creates the store, its directory or its lock file, and an unwritable or unreadable store surfaces as the typed `AnthropicStoreError` (`code` `store_unreadable`, its own `next_call`), never a raw `PermissionError`/`OSError`. Before, `_store_lock` took the write lock with `O_RDWR|O_CREAT` on every resolve, so a read-only store directory crashed `load`, `resolve`, `ensure_fresh` and `cli auth status` with a raw `PermissionError`, and every resolve created the lock file.
- A retired/removed/superseded bound Anthropic generation that reaches the runner is a typed terminal: `runner_run_loop` maps the typed `AnthropicSourceError` to `credential_unavailable: … | next: python3 -m agent_gateway.cli auth login anthropic` instead of "Provider startup failed: could not create client", and `runner_stream_turn`'s retry loop recognizes the typed error as a credential failure and rotates through the resolver to the next eligible generation exactly like a 401/429 (a frozen generation bind still fails typed at materialization, with no sibling fallback).
- An autonomous child's containment policy grants read-only access to the org Anthropic credential store directory its exact-generation resolve opens (`resolve_anthropic_auth_store_path` with the child's env), derived from the store-path owner, and creates/grant nothing when that directory does not exist. Before, every resolve wrote to the store with `O_RDWR|O_CREAT`, so a Landlock-contained child (granted only `USER_DATA_DIR/users/<id>`) hit `EACCES` on the org store lock even with a user-scoped store.
- A job spill sink's reads (`resolve_spill_producer`, `read_spill_result`, `resolve_job_spill_producer`) validate the parent root, `jobs` and the job directory as existing non-symlink directories, as publication does, without creating them; before, a symlinked `jobs` directory was followed to another tree's spills.

## 0.24.1 (2026-10-08)

### Breaking

- Investment facade claims use version 4 and `kind=facade`, signing the executing
  admitted tenant alongside the Risk subject. Consumers migrate their facade
  verifier with the package upgrade. Selected-content version 2 and
  job-principal version 3 retain their distinct forms.
- `ApprovalRequestStore` adds the required Protocol members `locate_request` and `_locate_request_for_decision`; custom store implementations must provide both.
- `TaskRegistry.adopt_interrupted()` is removed in favor of `adopt_reconstructed()`, which keeps an existing canonical live entry or adopts a durable reconstruction regardless of task state.
- `resume_admitted_successor()` requires the keyword-only `on_park` (an async callback or `None`) and installs it before the successor worker starts.
- `dispatch_identity()` requires the keyword-only `attempt_lineage` (`None` for an initial dispatch, a trusted async resume-ancestry lookup for a successor).
- `make_resume_handler()` requires the keyword-only `operation_resume_bindings` (`None` when no operation-specific resume wiring is installed), and `AgentRunner.resume_sub_agent()` requires `usage_aggregator`.
- `ToolDispatcherApprovalStore` adds the required Protocol members `_read_executable_binding_for_executor`, `_read_completed_executable_result_for_executor`, `_claim_executable_binding_for_executor` and `_complete_executable_binding_for_executor`.
- The autonomous event channel adds the `PRIVATE_EXECUTABLE_CAPTURE` frame: `AutonomousEventChannelParent.receive_next()` can return `AutonomousPrivateExecutableCapture`, and bulk `receive()` rejects a stream containing one.
- `create_delegated_autonomous_approval()` requires a verified `AutonomousClaimBroker` even when no capture is supplied.
- Approval clocks are removed: no elapsed time denies, expires or times out an approval. `agent_gateway.approval_settings` and `GATEWAY_APPROVAL_WAIT_SECONDS` are deleted; the `approval_timeout` dispatcher error and SDK `[approval_timeout]` interrupt are no longer produced.
- `await_user_approval_via_pending_tools()` drops `approval_store` and `timeout_seconds`, requires a session, and returns the decision dict (never `None`); its wait ends on the decision or cancellation. `run_approval_lifecycle()` drops `approval_queue_timeout_seconds_fn`, and its result no longer carries `timeout`. `ApprovalWaitStore` is folded into `ApprovalLifecycleStore`.
- `effective_trade_approval_expiry_seconds()` drops `max_wait_seconds` and returns `float | None` (`None` when neither the policy nor a trade preview sets a window); `effective_trade_approval_decision()` drops `approval_wait_seconds_fn`.
- `ApprovalCallback` and `RequestApproval` callbacks return a decision, never `None`.
- `SQLiteApprovalStore.expire_pending()` and `expire_prepared_business_model_changes()`, `prepared_business_model_store.expire_pending()` and `ApprovalMaintenanceResult.approvals_expired` are removed; `maintain_pending()` drops `now`, and `expire_pending_loop` is renamed `maintain_pending_loop` (prepared reconciliation only). A vote recorded after a request's `expires_at` is accepted.
- `DELEGATED_APPROVAL_EXPIRY_SECONDS` is removed: delegated requests are recorded with `expires_at=None`. `SingleUserApprovalPolicy` asks with no expiry, prepared BusinessModel rows accept `expires_at=None`, and the lifecycle no longer stamps a fifteen-minute expiry on them.
- `SQLiteApprovalStore.claim_raw_patch_authorization()` no longer refuses an approval whose `expires_at` has passed; identity, prepared-digest and single-claim checks are unchanged. `GatewaySession.approval_expire_pending_task` is removed.
- `AUTONOMOUS_APPROVAL_CHANNEL_DEFAULT_RECEIVE_TIMEOUT_SECONDS` is removed: `create_autonomous_approval_channel()` and `adopt_inherited_autonomous_approval_channel()` default `receive_timeout_seconds` to `None`, so a delegated child waits for its next decision until one arrives or the parent closes the channel. Send deadlines are unchanged.

### Added

- `ToolDispatcher.execute_approved_binding(*, job_id, tool_call_id, nonce, abort_event, on_executed_prepared_call)` executes the exact durably bound original call after approval: same job or a trusted resume successor, authenticated tenant, original grant membership and frozen credential generation; one claimed attempt, completed results replay, unknown MCP outcomes stay unknown.
- `continue_approved_child(runner, *, parked_task_id, job_id, tool_call_id, nonce, on_complete, on_park)` (host-side) mints the ordinary resume successor with the original `ToolGrant` object and, before the provider runs, executes the approved original call once through the successor's `execute_approved_binding`, replacing only that tool use's synthetic result.
- Autonomous children send the original approved call's executable operands on a private event-channel frame (`AutonomousEventChannelChild.send_private_executable_capture`); the parent verifies identity against the signed launch envelope and records the private binding before publishing the request.
- `AgentRunner.attach_background_task(task_id, *, on_complete, on_park)` attaches lifecycle callbacks to a live or adopted durable task without starting it or resetting its state; `OperationResumeBinding` supplies scoped local handlers, an operation-selected usage aggregator and an optional settlement callback that `make_resume_handler()` applies after releasing activity ownership.
- `resume_binding_for(runner, task_id)` returns the adopted entry plus prior durable journal evidence and the operation's resume bindings when a restored learning-fork child asks.
- `TaskRegistry.commit_parked_termination()` and `restore_committed_awaiting()` publish a durable parked cancellation and restore an interrupted projection to its committed approval park.
- `inherited_operation_declaration()` derives a child declaration from the parent's tool ceiling using catalog-owned capabilities and effects, picks the narrowest admitting workspace scope, and excludes effect-less routes with a warning.
- `learning_child_session_id(job_id)` derives a learning fork's session id from its logical job id.

### Changed

- `resume_admitted_successor` documents its cancellation contract: caller cancellation leaves initialization running with an unknown outcome, retrying the same successor returns its live entry, and an error result is returned only before a worker exists.
- `TaskRegistry.load_from_events()` replays ordered `task_terminated` records as cancelled parked attempts without replacing the original park receipt (a durable event-log record; no SQLite change).
- `ToolDispatcher` execution audits use canonical result settlement and semantic tool-error classification, and approval-binding and planned-write errors carry recovery guidance in `data.next_call` plus `approval_id`, `tool_call_id` and `state` when known.

### Fixed

- Parked skill settlement is nonfinal: `classify_child_outcome()` classifies
  `awaiting_approval` without error and with `is_final=False`, emitting no
  terminal `skill_result_captured` event and leaving durable run and outcome
  counters unincremented until the final outcome is published.

- A parked background task (`awaiting_approval`) stays non-terminal; its park callback fires once after the durable park commits, including when the append acknowledgement is lost after fsync; `terminate_parked_background_task` stops a parked task by journaling one `task_terminated` with the same admission and full cumulative usage under the original task finalization lock.
- Approval decisions resolve the durable request under the authenticated tenant and original call/nonce when the live queue is gone; the vote commits before the installed root or child continuation hook runs, and an absent hook reports the uninstalled owner.
- `collect_run_output`, `build_state_payload` and `format_run_summary` keep `awaiting_approval` a non-error autonomous outcome, retain approval references only while parked, and display the pending approval instead of reporting completion.
- `RunnerSessionLifecycleMixin` accepts child-authored messages addressed to the root mailbox and reconciles their consumption through the owning task and the consumer's attach provenance.
- `make_resume_handler` adopts reconstructed parked tasks into the canonical registry, serializes admitted-successor installation with a parked source's STOP, discards an unstarted successor whose source has terminated, and holds the source lock until shielded initialization settles after caller cancellation.
- A credential rotation that lands on an untried pool member no longer spends a transient stream retry, so a run can cycle through all parked members before the turn fails.

## 0.24.0 (2026-10-08)

### Breaking

- `ToolDispatcher` requires the keyword-only `capability_bind`, the frozen bind of the execution it dispatches for; `fork_child()` requires the fork execution's `capability_bind` as well. Investment callers migrate together with the `>=0.24,<0.25` dependency range: production `research/task_runner.py` (two sites) and `research/web.py`, and five sites in `tests/unit/test_capability_task_runner_policy.py`. `build_tool_dispatcher()` requires the same argument.
- `CapabilityExecutionResolver.select_bind()` and `.resolve()` remove `role_map`, `role_map_source` and `requested_role_source`; pass the frozen `selection_snapshot` instead.
- `RootTurnRecord` removes `routes_json` and replaces `grant_routes_digest` with `grant_digest`; `SQLiteApprovalStore.record_root_turn()` removes `routes`. On open, `SQLiteApprovalStore` rebuilds the 0.23.1 `approval_root_turns` table, preserving rows, executable references and indexes while recomputing grant digests. Snapshot digests are recomputed only after validating the original snapshot; altered rows retain their original digest and remain unreadable as `snapshot_mismatch`.
- `AgentRunnerDispatcher` implementations must provide `replace_capability_bind()` and `local_tool_handlers()`, and accept the required keyword-only `capability_bind` in `fork_child()`.
- `issue_investment_capability_claim()` requires the keyword-only `tenant` argument and an authenticated `AdmittedTenant`; the emitted facade claim remains version 1.
- `run_approval_lifecycle()` requires `executable_capture` (pass `None` without native capture); `ApprovalLifecycleStore` implementations must provide `record_executable_binding()` and `link_root_turn_executable_binding()`.

- `ToolDispatcher.fork_child` requires `spawning_turn`, captured synchronously
  with `capture_spawning_turn()` before scheduling the fork. Fork request
  handoffs carry that scope so learning-fork approvals retain the submitting
  job and root turn even if a later turn starts before the worker runs.
  Independently admitted child identities retain their own job context and
  do not attach approval bindings to the parent's root turn.
- Code execution no longer reads or consumes legacy computation JSON sidecars.
  Native nested-call provenance and settled `dispatch.sources` remain available
  in terminal results; the sidecar-only size/count limits and deduplication are removed.

### Added

- `RootTurnAdmission` and `admit_root_turn()`, `capture_root_turn()`, `current_root_turn()`, `record_root_turn_admission()` and `link_root_park()` capture each root turn’s exact authority and link parked calls to its durable snapshot.
- `reserve_admitted_successor()` and `resume_admitted_successor()` provide a trusted host entry for workflow-owner-admitted successors, separate from model-driven resume.
- `child_gateway_session()` constructs child sessions from admitted tenancy and materialized child credentials.
- `BoundCapabilityExecution.resolver` retains its materializing resolver; `CapabilityExecutionResolver.rebind_rotated_credential()` authorizes a rotated credential generation under a new exact bind.
- `ToolDispatcher.replace_capability_bind()` updates the current credential bind without changing execution authority; `local_tool_handlers()` exposes configured job-rebound local handlers.

### Changed

- `ToolDispatcher.dispatch_prepared()` captures the original native prepared call and dispatch context in private approval custody before publishing a park, including the executing job, tenant and credential generation.
- `run_autonomous()` records root-turn admission before root tool dispatch; SDK approval calls can link durable requests to root turns without native executable capture.

### Fixed

- An uncaptured `GatewaySession` declares absent admitted job context as `None`. Investment claim issuance returns its typed authority gap rather than failing on an undeclared attribute.
- `ToolDispatcher.fork_child()` retains the spawning turn’s admitted job context and root-turn admission even after the shared session advances, and carries the fork execution's capability bind so learning forks rotate runner and dispatcher together.
- `AgentRunner` and `send_prompt()` rebind rotated credentials through the execution’s resolver; `make_run_agent_handler()` resolves descendants through the live execution’s resolver rather than stale construction-time credentials. `run_autonomous()` pairs a prebound execution that lacks a resolver with an explicitly supplied resolver before constructing its runner.
- `resume_admitted_successor()` tells the model the workflow owner’s frozen `resume_instruction`.
- `SQLiteApprovalStore` serializes secure connection open and close across stores and processes to prevent concurrent WAL/SHM unlink races; its executable-result lookup reports claimed execution as `execution_outcome_unknown` rather than an absent result.
- `code_execute` prepends `extra_env` values only for `PATH` and `PYTHONPATH`; scalar environment variables replace inherited values.
- `SessionContextBuilder.build()` drains the initial fork-seed existence lookup as well as the append before cancellation completes.
- `AgentRunner` preserves exact root-writer mailbox consumption lineage without requiring or fabricating a child id.
- `AutonomousRegistryStartMixin` registers prepared session-log launch inputs through the admitted child environment projection instead of injecting them afterward.

## 0.23.1 (2026-10-08)

This heading covers every change since 0.21.1, because 0.22.0, 0.22.2 and 0.23.0 were
published without their own. 0.23.1 was cut as a patch, but it carries the breaking
changes listed next. No in-forest consumer (Risk, Investment) calls the changed APIs.

### Breaking

- `dispatch_identity()` requires the keyword-only arguments `execution` and `context`.
  `execution` is taken as given (`None` is a resolved absence and is no longer derived
  from the session), and `DispatchIdentity` gains a required `context` field.
- `agent_gateway.sub_agent_capability` is removed; operations author their execution
  class.
- (0.23.0) `select_anthropic_credential()` and `rotate_anthropic_credential()` are
  removed; use `select_anthropic_credential_source()` and
  `rotate_anthropic_credential_source()`.

### Changed

- Investment job controls can carry an exact-operation signed job-principal
  claim without a business skill grant. The four controls are submit, steer,
  pipeline start and benchmark start. Facade v1 and selected-content v2 remain
  unchanged in this additive release; tenant-bearing facade v4 ships separately.
- `DispatchIdentity` requires the executing admitted context independently of
  its credential session. Spawn, resume and native child dispatch retain their
  own job identity, including sessionless admitted execution.
- Root mailbox consumption accepts root-writer- and child-authored sent facts
  without rewriting sender provenance or fabricating a child namespace.
  Recipient authority comes from the bound registry owner; the consumer writer
  comes from an earlier matching attach, including historical replay.
  Child-recipient lineage and exact binding/conflict checks remain enforced,
  and consumption audits remain replay-idempotent.

- Approval executable bindings are private, separate from redacted approval
  projections. The existing SQLite owner preserves original prepared operands,
  backend, job/call/nonce/tenant identity and credential generation reference.
  Original-call reservation uses a compare-and-swap; completed calls recover
  their exact private result, while a lost or unfinished outcome has no timed
  takeover. Canonical task/completion model results retain their types and child
  evidence. This storage change does not remove approval clocks or publish a
  parked continuation.
  Secure connection open/close now holds a verified parent-directory lock across
  WAL/SHM preflight and cleanup, preventing concurrent sidecar unlink races.
  Read-only result lookup reports an existing claim as outcome unknown; valid
  completed results still recover exactly without a second invocation.

- Mailbox sends and ordinary-result, workflow-output and spill reads admit the
  executing job's scope. Child handlers are rebound at spawn and resume; linked
  per-runner registries address parents and siblings without a second registry.
  `run_agent.handles` explicitly delegates readable handles, while
  `send_message.handle_refs` remains citation-only. Child spills live under their
  own job roots and retain pointer/manifest byte-integrity verification.
  Supported package entries capture authenticated root authority before the
  first handle read and expose their root through the existing drained mailbox.
  Autonomous admitted jobs retain their physical job identity. Completed
  foreground registries release their tree links after live descendants and
  completion reconciliation settle. Terminal workflow author failures remain
  readable without an adopted phase or fabricated output publications.
  Catalog-backed `run_agent` admission forwards the operation owner's declared
  effort to the existing provider-bind selection.
  Canonical ordinary content reads include inline narrative and projection
  sources, not only overflow handles; presentation does not create a second
  access rule. Explicit read-grant selectors and exact-byte verification remain.
  Closed background-owner registries release obsolete roster links after their
  parent task is evicted, without rewriting omitted notifications or losing
  durable results; live descendants and detached finalizers retain their links
  until actual settlement.

- BREAKING: run hard caps are gone (`61babe3020a6`..`c308d64d5cdd`). `AgentRunner`
  and `AgentRunner.run()` lose `max_budget_usd`, `max_turns`, `on_max_turns`;
  `AgentSDKConfig`, `ChatRuntime` and `SubAgentConfig` lose the same fields.
  Primary runs no longer carry any ceiling; a delegated run meets one soft
  ladder (`runner_soft_budget.SoftBudgetLadder`) that steers at its threshold,
  forces a final report at 1.5×, and aborts only after grace. The events are
  `soft_budget_steer` / `soft_budget_final`; the terminal is
  `interrupted` with `reason: "soft_budget_abort"`. `max_turns_reached` and
  `budget_exceeded` events and the `turns_exhausted` / `budget_exhausted`
  settlement classes are deleted. Cost stays measured on
  `stream_complete.usage.estimated_cost`. Model: `docs/engineering/soft-budget-containment-reference.md`.
- BREAKING: a background child is never refused for the in-flight count.
  `TaskRegistry.admit` loses `reject_over_capacity`, and
  `runner_background_tasks.background_task_limit_error` (code
  `max_background_tasks`) is deleted. Every admitted child registers, and
  execution waits on the sub-agent semaphore (`max_concurrent_sub_agents`).
  `TaskRegistry(max_inflight=)` now only sizes the notification-retrieval
  retention limit.
- BREAKING: `AUTONOMOUS_CAPABILITY_ENVELOPE_MAX_BYTES` is deleted, and the signed
  launch envelope no longer refuses sign or decode by size. The
  `AUTONOMOUS_CAPABILITY_ENVELOPE_MAX_TTL_SECONDS` constant is deleted (it had no
  reader). The 256-character dispatch-scope caps (`AutonomousDispatchScope`, the
  manifest scope normalizer, the lifecycle `portfolio_id`) are gone.
- Autonomous capability binding no longer checks `run_mode` equality between the
  persisted bind and the resume/launch request. The exact persisted-bind equality
  and the credential actor match are unchanged.
- `spawn_fork_agent` no longer checks that the bind is `node.fork` or that the result
  mode is narrative. The canvas build no longer refuses a finished compile whose
  output exceeds 128 KiB; the timeout and the Linux rlimits are the bounds.
  `BROKERAGE_CONNECT_REQUIRED` is gone from the child environment passthrough.

- BREAKING: an MCP tool call no longer has a deadline (GP19/GA-N2). The
  per-tool and per-server seconds (`default_tool_timeout`, `timeout_overrides`,
  `tool_timeout_overrides`, a registration's `*_timeout_seconds`) are expected
  durations: past one, `agent_gateway.mcp_client` logs one warning with the tool,
  expected and elapsed seconds, and the call keeps waiting for its result. The
  SDK gets `read_timeout_seconds=None` (`McpClientSession.call_tool` now takes
  `float | None`); only the caller's `abort_event` cancels a call. The same
  holds for local tools: `AgentRunner(tool_call_timeout=)` is the expected
  duration of a local tool call (logged on `agent_gateway.runner` when exceeded),
  never a `tool_timeout` cancellation; transient-failure retries are bounded by
  the attempt count alone (`retry_decision` loses `wall_clock_exhausted`).
- The per-profile provider client timeout and stream-stall override are
  deleted (`gateway-policy-denials-derive-from-registration`, TC9/TC37): no
  profile sets `client_timeout` or `stream_stall_timeout`, xAI and Codex no
  longer default a 120s read deadline, and the stream watchdog
  (`runner_streaming.py`) is the one hung-stream bound, applied to every run
  alike. Its terminal error names the attempts.
- `investment_capability_server_load_error` is deleted (GP22 sibling): loading
  `idea-workbench-mcp` is not grant-gated; the claim-gated facade tools are
  authorized per call by claim issuance. The issuer no longer keeps a second
  hand list of facade tools beside the skill note's declared grant.

- BREAKING: investment-capability grants come from each skill's own note
  (`gateway-policy-denials-derive-from-registration`, GP21–GP23).
  `INVESTMENT_CAPABILITY_SKILL_GRANTS` and `InvestmentCapabilitySkillGrant`
  are removed; the application binds the skill-name → `InvestmentCapabilityGrant`
  projection of its notes' `semantic_metadata.investment_grant` with
  `configure_investment_capability_grants` (unbound, no skill holds a grant).
  The claim issuer and inline `invoke_skill` facade grant read that binding.
  Quant claims carry `max_wall_clock_seconds` and `max_tokens` only;
  `QUANT_RESEARCH_APPROVED_BUDGET_CEILINGS` is removed and no turn or cost
  number is minted. Package `0.22.1` requires `hank-model-authority>=1.3,<2`
  so a published-dependency install has `require_registered_capability_bind`.
- The Anthropic provider rate bucket's wait is measured, not silent:
  `AnthropicTokenBucket.acquire` returns the seconds waited and the call's
  turn usage carries `provider_wait_ms` when a wait happened (GP14).
- BREAKING: control-plane refusals stand only with a written reason
  (`control-plane-refusals-justified-or-deleted`). Schedules: a stored record
  with no `dispatch_role` fires as `invite` (never `owner`) and records
  `last_fire_warning`; `DELETE /control/schedules/:name` takes no `confirm`;
  web sessions may create task-mode schedules and read operator schedule logs
  (`web_control_raw_schedule_forbidden`, `web_control_schedule_logs_forbidden`
  removed); the launchd create shape `CreateLaunchdScheduleRequest` is removed;
  dispatch text length refusals are gone and `dispatch_text_lengths` is on the
  record. The dispatch-scope validator owns its outcome: it returns a redacted
  scope or raises its own `HTTPException`, and any other failure surfaces as a
  crash (`dispatch_scope_validation_failed` removed). Valuation-ready batches warn
  `corpus_not_ready` instead of refusing, and `missing_corpus_requirements`,
  `CORPUS_GATED_PIPELINE_TEMPLATES` and the valuation-ready skill guard are
  removed. Readable resources carry any `content_type` and any size; an
  unknown event `schema_version` projects as v1. Commercial claim and
  work-authorization lifetimes are not capped at 300 s; commercial headers on
  a gateway with no or a disabled commercial gate are ignored, not 403, with no
  log line (`commercial_work_start_disabled` removed); unknown model-entitled
  capabilities grant nothing instead of raising; `AuthConfig` no longer
  refuses selection fields; usage/work-start drift no longer fails the turn.
  `/chat` admits the normalizer purpose; saved model preferences are not
  refused by capability class; `_default` is an ordinary user id.
- BREAKING: child, fork and autonomous runs carry no name-based exclusions or
  scope receipts (`child-run-receipts-and-exclusions-deleted`). A `run_agent`
  child's surface is its grant with nothing subtracted by name: the default
  `run_agent` / `get_agent_result_content` / `get_background_result` /
  `send_message` exclusion, the skill `extra_excluded_tools` subtraction on the
  profile path and the "cannot spawn further sub-agents" prompt sentence are
  gone. A fork runs on its parent's wire surface: `FORK_ORCHESTRATION_TOOLS`,
  `LEARNING_FORK_ALLOWED_TOOLS`, `ForkPolicyDispatcher` (`fork_policy_denied`),
  `build_side_quest_tool_decisions`, `build_learning_fork_tool_decisions` and
  the `fork_scope_receipt` module and event are removed.
- BREAKING: fork caps are measurements. `learn_fork_enabled` and
  `HANK_LEARN_FORK_ENABLED`, `HANK_LEARN_FORK_GLOBAL_CONCURRENCY`,
  `HANK_LEARN_FORK_DAILY_INVOCATION_QUOTA`, `HANK_LEARN_FORK_DAILY_BUDGET_USD`
  and `HANK_FORK_HANDOFF_MAX_BYTES` (with their `DEFAULT_*` constants and
  readers) are removed; `ForkAdmissionQuotaExceeded` and
  `ForkAdmissionBudgetExceeded` are removed and `ForkLedger.reserve_admission`
  returns an `AdmissionReservation` carrying the day's invocation count and
  charged microusd. `learning_fork_launched` telemetry carries `in_flight`,
  `day_invocations`, `day_charged_microusd` and the handoff's retained bytes.
  The fork suffix ceiling is removed: `FORK_SUFFIX_WRAP_UP_REMINDER`, the
  forced-final clamp, `HANK_FORK_SUFFIX_MAX_TOKENS`,
  `DEFAULT_FORK_SUFFIX_MAX_TOKENS`, `fork_suffix_max_tokens()` and the
  `spawn_fork_agent(suffix_ceiling=)` parameter are gone, and the
  `fork_measurements` record carries `suffix_tokens`.
- BREAKING: autonomous launch refuses less. The `autonomous_concurrency_limit`
  429 is gone (the in-flight count is recorded as
  `autonomous_in_flight_at_start` on the task and its manifest);
  `AUTONOMOUS_CREDENTIAL_HANDOFF_MAX_BYTES` and its refusals are removed
  (`credential_handoff_bytes` is recorded on the manifest); a resumed run no
  longer has to repeat its origin's mode and skill, and a capability binding no
  longer couples its source to the run mode. The child environment projection
  is one list in `child_environment.py` (`AUTONOMOUS_CHILD_ENVIRONMENT`),
  applied to every autonomous child alike instead of varying by profile.
  `deliver=False` (`--no-deliver`) is accepted for every mode and suppresses
  once/pack Telegram delivery.
- `spawn_sub_agent` / `resume_sub_agent` no longer require a `node.*`
  capability bind; an unmapped delegation role resolves from registration
  instead of raising (`DelegationRoleResolutionError` is removed); a persisted
  `ToolGrant` is no longer re-verified against its digest or route order.
  The coordinator's `worker_excluded_tools` no longer subtracts from a child.
  `resume` no longer abandons a non-resumable or model-writer operation
  (`not_resumable`, `model_writer_resume_unsupported`) or a chain past its
  depth (`max_resume_chain_depth`); the successor's `tool_input` records
  `resume_chain_depth`, and `resume_task_id_override` returns the successor id
  alone. Child evidence past its canonical bound no longer fails the child
  (`admission_rejected` is removed): the result settles on its own terms and
  its mechanical outcome is `partial` with `child_evidence` unmet.
- `code_execute` accepts any `timeout_ms` at or above its floor and reports
  the requested `timeout_ms` on its result; the container kill is the bound.
  The canvas import allowlist is read from the canvas-kit manifest's
  `externals` instead of three hand-written copies.
- Agent results carry the reason and the count in turn
  (`agent-results-carry-the-reason-and-the-count-in-turn`).
  `make_error_result` always writes `error.data.next_call`: the producer's
  value, or an explicit `null` when it names no next action. A
  `tool_excluded` result carries `data.excluding_owner` (`profile`, `skill_or_operation_grant`
  or `role`) and `next_call: null` on every hit; a repeated excluded call no
  longer forces a final turn. The FMS-commit and output-file run exclusions
  are removed (money stays at the approval policy, hosted file output at its
  interceptor). The soft-budget steer notice names the run's `observed`
  provider requests and its `threshold` (`soft_budget_steer_notice`).
  `session_recap.tool_calls_summary.measurements` folds the approval
  decisions sent (`decisions_sent`, `frame_bytes`), the learning fork's
  `in_flight`, `day_invocations`, `day_charged_microusd` and
  `retained_bytes`, the skill run's `lease_fence_bytes`, and a `model_calls`
  total of `model_*` tool calls (`RUN_MEASUREMENT_FIELDS`,
  `fold_run_measurements`); an autonomous child's recap also carries
  `autonomous_in_flight_at_start` and `credential_handoff_bytes`.
  `ResolverResult.unknown_model_entitled_capabilities` names the
  model-entitled capabilities the resolver supplied that match no registered
  capability. A commercial work-start 403 (`commercial_work_authority_invalid`)
  names the verifier's refusal code in its message. A sub-agent
  `invalid_context` result names the failing input in `details.field` and
  `details.reason`, with `next_call: null`.

## 0.21.1 (2026-09-29)

### Changed

- Requires `hank-model-authority>=1.2,<2` (schema `model-authority/2.1`).
- The Anthropic adapter turns thinking off with the entry's
  `compat.thinking.off_value`: at effort `none`, a non-null off value yields
  `{"thinking": {"type": <off_value>}}` alone (no `display`, no
  `output_config`) — `disabled` for Sonnet 5, `between_tools` for an entry
  that names it (Claude Sonnet 5.5 refuses `disabled`) — and no thinking field
  when the off value is null.
- `compat.tool_choice_forcing` controls lone-tool forcing: `any` always forces,
  `thinking_off_only` forces only when thinking is off, and `never` sends auto.
  Multiple offered tools use auto.

## 0.21.0 (2026-09-29)

### Changed

- BREAKING: the model authority — registry, selection policy, capability
  resolver, rate tables, effort vocabulary and `CapabilityBind` — moved to the
  new distribution `hank-model-authority` (import `model_authority`), a new
  dependency (`hank-model-authority>=1.0,<2`). `agent_gateway.model_registry`,
  `agent_gateway.capability_binding`, `agent_gateway.rates`,
  `agent_gateway.thinking` and the package-root re-exports of their names are
  removed with no aliases; import from `model_authority.current`,
  `.registry`, `.selection`, `.binding`, `.bind`, `.capabilities`, `.rates` and
  `.thinking`. `agent_workflow_contracts.CapabilityBind` is removed: use
  `model_authority.bind.CapabilityBind`; the wire schema
  (`capability-bind.schema.json`) is unchanged. The package no longer ships
  `model_authority/*.yaml` or `rates/*.json`.
- BREAKING: adapters derive `ModelInfo` from the model's registry entry, its
  `compat:` block and the rate tables. The model-ID tag tables in the
  Anthropic, OpenAI Responses, Codex and xAI providers are gone, including
  `providers/codex_model_info.py`; a model ID with no registry entry is not
  callable.
- BREAKING: `HANK_MODEL_AUTHORITY_DIR` — a directory holding
  `model-authority.yaml` and `rates/*.json` — replaces
  `AGENT_GATEWAY_MODEL_REGISTRY_FILE`, `AGENT_GATEWAY_MODEL_SELECTION_FILE` and
  `AGENT_GATEWAY_RATES_FILE`, which are no longer read. Unset, the copy
  packaged in `hank-model-authority` loads. The autonomous runner projects
  `HANK_MODEL_AUTHORITY_DIR` into its child environment where it projected
  the rates-file variable. A registry or selection revision now ships as a
  deploy of that directory, not as a gateway release.
- A model turn the provider ends with `stop_reason=refusal` completes as a
  refusal instead of a failure. The runner keeps the delivered text as the
  turn's output, persists the `assistant_message` with `stop_reason: refusal`,
  appends a client-visible `refusal` event carrying the provider's
  `stop_details.category` and `explanation` verbatim plus guidance to start a
  fresh conversation, and closes with `stream_complete` `completed`. A refused
  `run_agent` child settles `interrupted` with `terminal_reason`
  `refusal: <category>` and keeps its narrative. Previously a refusal fell
  through to `terminal_outcome_unproven`: an `error` event, a `run_error`
  settlement, and a child `runtime_error` with its text discarded.
- BREAKING: `agent.yaml` loading refuses unknown top-level keys again:
  `load_agent_project_config` raises `AgentProjectError` naming each one, so a
  typo such as `max_buget_usd` fails at load instead of running with no budget
  cap. Keys an earlier `agent init` scaffold wrote and the schema later retired
  (`per_turn_timeout`, `provider`, `model`) still load, with a warning naming
  each retired key; their values are ignored. Reverses the 0.20.0 log-and-ignore
  rule for keys the product never wrote.
- Fork children (`spawn_fork_agent`) run under the same parent-side activity
  guard as spawned and resumed sub-agents: a fork silent past
  `SUB_AGENT_ACTIVITY_GAP` with no tool in flight is cancelled and settles
  `interrupted` with `terminal_reason` `stalled: …`, instead of hanging and
  holding its fork-registry session and concurrency slots.
- A child streaming a portable-compaction summary emits `heartbeat` events
  through its event path while the summary streams, so the parent activity
  guard no longer settles a healthy child `stalled` mid-compaction; a summary
  that sends nothing is still settled `stalled`.

## 0.20.1 (2026-09-28)

### Fixed

- `send_prompt` / `send_prompt_sync` rotate credentials the way a runner turn
  does. A failure the provider classifies as a credential failure that a
  sibling can answer (`classify_credential_failure` → `next_credential`: 429
  and auth-class rejections) parks the bound credential and retries the same
  bind on the next pool member, once per member; with no unblocked sibling the
  last provider rejection is raised unchanged. Previously one refused or
  rate-limited pool member failed every out-of-gateway prompt.
- A 403 carrying `oauth_not_allowed_for_organization` classifies as `auth`
  (rotatable) from its error code. Previously it rotated only because the
  provider's prose message contained the word "authentication"; a body that
  carried the code alone fell through to the 403 `billing` branch and was
  never rotated.

## 0.20.0 (2026-09-28)

### Fixed

- A chat turn that runs past its session's TTL keeps its tools. Token
  verification, session cleanup and turn admission read the TTL through one
  predicate, `session_ttl_elapsed`, which keeps a session live while it holds
  a turn that has not published its terminal event. Previously every tool call
  that authenticated with the session's token was refused `Session expired`
  once the turn crossed `expires_at`, and the cleanup loop cancelled the turn.
  The TTL still applies after the turn ends: a turn attaches only while the
  TTL has not elapsed, so an expired session cannot start a new turn, even
  with a token accepted while the previous turn was still answering.
- A fork child records its dispatcher boundary events (interceptor,
  input-validation and approval audit events) in its own event log under its
  own session id. Previously the child's dispatcher was a shallow copy whose
  boundary-event projection still wrote to the parent's log, and on a
  wrapping dispatcher the copy never rebound the log or session at all.
- A `run_agent` child's first message carries its admitted binding: the
  parent's objective under `Ticker: <T>` and `RESEARCH_FILE_ID=<n>`, the values
  its run context holds. Previously the child got the objective alone, so a
  child whose context tool takes `research_file_id` as an argument could admit
  the file and still report it missing.
- `anthropic.claude-opus-5-5` no longer advertises effort `none`: Opus 5.5
  rejects `thinking: {"type": "disabled"}`. `claude-opus-5-5` has its own
  model-info row (thinking cannot be disabled, omitted-effort default
  `medium`) and rate row ($4 / $20 per MTok, cache read $0.20, 5-minute cache
  write $5); it previously resolved by prefix to the Opus 5 rows. The
  `claude-sonnet-5` model-info row carries the published $2 / $10 standard
  price (cache read $0.20, write $2.50) instead of the cancelled $3 / $15
  increase, matching its rate row. Anthropic rate table version `2026-09-28`,
  source now names the pricing page.

### Added

- Model registry lifecycle `retired`: the provider no longer serves the
  entry's `upstream_model`. A selection policy that names a retired key as a
  default or allowed model fails admission. Resolution refuses a retired key
  with the new `CAPABILITY_RESOLUTION_CODES` member `capability_model_retired`
  (checked before policy allowance, for user-driven and internal selection
  alike), and reauthorizing a durable binding on a retired key refuses with
  the same code; the entry stays in the registry so the binding names why it
  cannot run. A saved preference on a retired key is reported `model_hidden`
  and the capability default applies.
- `scripts/model_registry_liveness.py` (repository development check, not
  shipped in the wheel and not a runtime gate) lists registry entries whose
  Anthropic `upstream_model` the Models API no longer serves; exit 1 when any
  are found. Providers without a liveness adapter are reported skipped.

### Changed

- Adaptive thinking is requested with `display: "summarized"` on every
  adaptive Anthropic model. Thinking text streams as `thinking_delta`, is
  stored in the assistant message's thinking block beside its signature, and
  keeps the stream stall guard fed through long thinking phases (the silent
  phase reached 337 s on opus-5 at effort high). Budget-mode thinking is
  unchanged. Resumed sessions carry the logged `provider` onto replayed
  assistant messages, so same-provider same-model thinking blocks replay with
  their signatures; messages from logs that never recorded `provider` still
  convert thinking to text.
- `agent_workflow_contracts.research_file_contract.context_text_with_run_binding(
  context_text, *, ticker, research_file_id)` is the one composer of the binding
  header a model reads; embedding applications render run and skill contexts
  through it.
- `GatewayServerConfig.transcript_retention_days` now defaults to `0`, which
  deletes nothing. An application that configures `transcript_dir` and says
  nothing about retention previously swept transcripts and their `.meta.json`
  sidecars at seven days. The sweeper is unchanged and a positive value still
  enforces that horizon.
- BREAKING: `ToolDispatcher.with_scoped_local_handler(tool_name, scope)` is
  replaced by `ToolDispatcher.fork_child(*, event_log, session_id,
  local_handler_scopes=None)`, which binds the child's event log, session id
  and scoped local handlers in one clone; `AgentRunnerDispatcher` declares it,
  and `spawn_fork_agent` takes the parent dispatcher plus
  `local_handler_scopes` and calls it.
- BREAKING: `per_turn_timeout` is removed from `AgentRunner`, `create_agent`,
  `run_autonomous`, `GatewayServerConfig`, `AgentProjectConfig`, the sub-agent
  and fork spawners and the `PARENT_PER_TURN_TIMEOUT` child-env allow-list. No
  model turn is cancelled for how long it has run; a turn ends on its own stop
  reason, the stream-gap stall watchdog, `max_turns` / `max_budget_usd`, a
  tool's own I/O timeout or the operator's cancel. While a turn streams the
  runner logs `Turn N streaming: elapsed=…s last_progress=…s ago events=…`
  every 60 s. `load_agent_project_config` now logs and ignores keys it does
  not read instead of raising `Unsupported agent config keys`, so an
  `agent.yaml` the scaffold wrote with `per_turn_timeout: 300` still loads.
- BREAKING: no wall clock bounds a `run_agent` child. Removed:
  `DEFAULT_SUB_AGENT_TIMEOUT_SECONDS`, the 2100 s `run_agent` dispatch cap
  (`run_agent` is now exempt from `tool_call_timeout`), the `timeout` argument
  of `spawn_sub_agent` / `resume_sub_agent` / `spawn_fork_agent`,
  `default_timeout` on `make_run_agent_handler` / `make_resume_handler`,
  `SkillProfile.timeout` (skill frontmatter `timeout:` is no longer read),
  `OperationRuntimePolicy.timeout_seconds`, `timeout_seconds` on `run_session` /
  `run_autonomous`, and the `SUB_AGENT_TIMEOUT`, `SUB_AGENT_SKILL_TIMEOUT` and
  `*_AGENT_TIMEOUT_SECONDS` child-env allow-list names. A wedged child ends by
  a parent-side activity guard instead: with no child event for
  `SUB_AGENT_ACTIVITY_GAP` (2 × `STREAM_THINKING_STALL_TIMEOUT`, 600 s) and no
  child tool call in flight, the child is cancelled and settles `interrupted`
  with `terminal_reason` `stalled: …` (`task_result_from_execution` takes
  `stalled` in place of `timed_out` / `timeout`). The stream guard's 60 s
  progress line also appends a `heartbeat` event (`elapsed_s`,
  `last_progress_s`, `events`) so a child composing a long tool input stays
  live to its parent.
- The chat SSE projection keeps the `heartbeat` liveness fields (`elapsed_s`,
  `last_progress_s`, `events`), so a client can show `working · 3m12s · last
  progress 4s ago` during a turn that streams no text; the TUI working row
  renders it. Provider pings still never reach the wire.
- Model registry and selection policy revision `2026-09-28.1` move every
  workload lane off superseded Anthropic ids:
  - `investment.biotech_review`: `anthropic.claude-sonnet-4-20250514-sdk` →
    `anthropic.claude-sonnet-5` at effort `none` (thinking disabled).
  - `investment.research_agent`: `anthropic.claude-sonnet-4-6-sdk` →
    `anthropic.claude-sonnet-5` at effort `none`.
  - `investment.newsletter`, `investment.earnings_transcript`:
    `anthropic.claude-haiku-4-5-20251001-gateway` →
    `anthropic.claude-haiku-4-5` (undated `claude-haiku-4-5`).
  - `risk.completion`, `risk.interpretation`: `anthropic.claude-sonnet-4-6-sdk`
    → new `anthropic.claude-sonnet-5-sdk` (`anthropic.sdk.messages`,
    `messages.adaptive`, `anthropic.byok`) at effort `none`.
  - `risk.asset_classification`, `risk.overview_editorial`:
    `anthropic.claude-haiku-4-5-20251001-sdk` → new
    `anthropic.claude-haiku-4-5-sdk` (`anthropic.sdk.messages`,
    `messages.adaptive`, `anthropic.byok`) at effort `none`.
  - `risk.document_ingest`: `anthropic.claude-opus-4-8-oauth` → new
    `anthropic.claude-opus-5-5-oauth` (`anthropic.sdk.messages`,
    `messages.oauth`, `anthropic.oauth`) at effort `none`: no thinking field
    is sent, so Opus 5.5 runs its default adaptive thinking.
  - Lifecycle: `anthropic.claude-sonnet-4-20250514-sdk` is `retired`;
    `anthropic.claude-sonnet-4-6-sdk`,
    `anthropic.claude-haiku-4-5-20251001-sdk`,
    `anthropic.claude-haiku-4-5-20251001-gateway` and
    `anthropic.claude-opus-4-8-oauth` are `deprecated`. No policy allows any
    of them.

## 0.19.0 (2026-09-16)

### Changed

- Require FastMCP 4 and MCP 2. Catalog pagination, request metadata,
  structured results, timeout/cancellation, and streamable-HTTP OAuth now use
  the MCP 2 SDK and httpx2 transport directly.
- Classify MCP transport failures by typed SDK error codes without replaying
  uncertain tool mutations.
- Provider extras support Anthropic 1.6, OpenAI 3.14, and Claude Agent SDK
  0.2.153; unrelated HTTP integrations continue to use httpx.

## 0.18.4 (2026-09-15)

### Fixed

- Bound MCP dependencies to supported SDK majors (`mcp<2`, `fastmcp<4`);
  newer majors remove the session APIs used by the gateway transport.
- Made package tests independent of the embedding product checkout: product
  integration scenarios live with the product, and generic fixtures and pytest
  configuration are package-owned.

## 0.18.2 (2026-09-15)

### Fixed

- Removed checkout-tree imports from the wheel, including lazy policy, artifact,
  batch, schedule, learning-fork, and reviewed-plan paths. Applications now supply
  their product implementations through explicit runtime configuration.
- Moved Hank's schema-backed artifact persistence, rendering and routes into the
  product API. Generic gateway installations no longer require Hank's schema,
  research, memory, scheduler, or Investment checkout.
- Added whole-package isolated import coverage against declared dependencies.

## 0.18.1 (2026-09-15)

### Fixed

- Autonomous children spawned from a pinned local runtime generation
  (`LOCAL_GATEWAY_RUNTIME_VERSION_ROOT`) keep the generation's import roots ahead of
  any inherited `PYTHONPATH`, and those roots now name the generation's installed
  Risk distributions directory (`ai-excel-addin/risk-dists`) instead of the Risk
  source tree. Production deployments without a pinned generation are unchanged.

## 0.18.0 (2026-09-15)

This is a pre-1.0 breaking-minor release. It describes the complete public
package delta from 0.17.4, not only the final release-preparation changes.
This section covers the packaged source through commit `35b5ce9d6`.

### Added

- Added immutable, dependency-neutral originated tool-definition records and
  an MCP catalog API that preserves each definition's exact local or MCP
  origin and MCP server owner. The existing dictionary-returning API remains a
  compatibility wrapper and returns fresh mutable copies in the same order.
- Added a lazy directory-backed control-skill catalog that identity-checks
  direct skill files, validates frontmatter and semantic metadata, and returns
  typed non-enumerating refusals for invalid or unavailable selectors.
- Added typed admitted-skill context and policy projections for autonomous,
  batch, control, delegated, and retry/resume execution. New admissions carry
  the compiler-owned skill identity, limits, capability requirements, prompt
  projection, and exact tool/server ceiling instead of reparsing product skill
  files inside the package.
- Added the closed `pack` control-run mode so a named autonomous pack can cross
  the HTTP/control carrier into the existing runner without an out-of-band
  process wrapper. Pack, task, skill, and once fields remain mutually
  exclusive.
- Added immutable live MCP route bindings, registered MCP tool descriptors,
  and policy-implementation registries. `McpClientManager` can expose the
  exact physical or logical route, provider definition, transport, alias
  provenance, and registration joined for each advertised tool.
- Added MCP input-preparation routes to `create_agent()` and
  `run_autonomous()`. Autonomous and server configuration can also inject the
  registered tool catalog, policy implementations, and preparation,
  redaction, planning, and approval context factories; server configuration
  can inject canonical control-profile list and load providers.
- Added explicit `DurableLocalApprovalRoute`, `ParentDelegatedApprovalRoute`,
  and `NoApprovalRoute` contracts plus the exported `ApprovalReuseMode`
  vocabulary for legacy, disabled, and exact reuse.
- Added owner-minted `NamedRefusal` transport errors and an
  `AutonomousFileControlAuthority` projection with required path, device, and
  inode identities for file-mode launch consumers.
- Added content-bound `spill:v1:` references and the bounded
  `tool_result_read` page/search contract. Autonomous spill roots can be
  selected with `AGENT_AUTONOMOUS_TOOL_RESULT_SPILL_DIR` and expire according
  to `AGENT_AUTONOMOUS_SPILL_TTL_HOURS`.
- Added `record_paths` to autonomous run and status responses, covering the
  task manifest, log, event stream, and tool-result spill directory.
- Added public `ToolDispatcher.run_context` and
  `with_scoped_local_handler()`. Scoped clones replace one existing local
  handler without mutating the parent and raise `KeyError` for an absent
  route; Excel dispatcher clones retain their Excel transport.
- Added root exports for `CAPABILITY_RESOLUTION_CODES`,
  `NON_INTERACTIVE_RUN_MODES`, and `SESSION_DRIVER_CAPABILITY`; capability
  resolution now includes `capability_selection_invalid`.
- Added durable learning-fork decision diagnostics, provider rate-limit
  scalars on `stream_retry` and `error` events, and the chars/4
  `est_system_tokens` and `est_tools_tokens` projections on
  `stream_complete.usage`.

### Changed

- **Breaking:** Replaced the exported `ControlSkillDefinition` contract with
  separate `ControlSkillSummary` and `ControlSkillDetail` contracts. Catalog
  listing now returns body-free summaries, while exact resolution returns a
  selected detail with its body; selector validation and the list/resolve
  protocol return types changed accordingly.
- Canvas artifact sources now use the source ledger's generated `SourceRecord`
  schema as their sole tool-definition and runtime authority. Caller-authored
  source mappings are normalized and validated before bundle construction, and
  malformed ledgers return typed source-stage diagnostics instead of surfacing
  as internal errors.
- Gateway tool assembly now consumes exact originated definitions, rejects
  incoherent MCP ownership and local/MCP name collisions, and retains provider
  payloads, catalog order, and fresh-copy behavior at compatibility boundaries.
- Product composition can now inject one compiled summary/detail catalog and
  one captured skill-context projection across prompt, control, admission, and
  lifecycle consumers. The generic package directory catalog remains available
  only for explicitly configured external clients; it is not unioned with or
  used as a fallback for the injected product authority.
- Autonomous launch envelopes, persisted run state, capability claims, and SDK
  runners now preserve the admitted skill facts needed by retry/resume rather
  than consulting mutable live definitions. Missing or incoherent new-admission
  facts fail closed while the explicit legacy resolver remains responsible for
  already persisted historical state.
- **Breaking:** `issue_investment_capability_claim()` requires the
  keyword-only `admitted_skill_execution_limits` argument. Quant-research
  claims require an exact `SkillExecutionLimits` value; other capability
  claims may pass `None`.
- **Breaking:** Moved the admitted-skill contracts from
  `agent_gateway.skill_admission` to `agent_gateway.skill_limits`, renamed
  `AdmittedSkillExecutionLimits` to `SkillExecutionLimits`, and renamed its
  mapping conversion functions accordingly.
- **Breaking:** Renamed `CapabilityResolutionError.receipt()` to
  `to_error()`; the returned error payload fields are unchanged.
- **Breaking:** `ToolDispatcher` now receives one `approval_route` instead of
  independent `store` and `policy` arguments, no longer accepts
  `mcp_identity_overrides`, and accepts registered catalog, policy,
  preparation, redaction, and approval callbacks as explicit construction
  inputs.
- **Breaking:** `BuildChatRuntime` is now one protocol: four positional-only
  arguments `(session, request, channel, auth_manager)` followed by the
  keyword-only `storage_root`. Signature sniffing and the legacy
  keyword-call variants were removed.
- The product MCP environment-passthrough table is now an immutable mapping
  of `frozenset` values. `McpClientManager` and startup accept
  `Mapping[str, AbstractSet[str]]`; other manager collection inputs accept
  abstract sets and mappings, including `Mapping[str, float]` timeout
  overrides.
- Public annotations now accept abstract excluded-tool sets, iterable state
  server collections, cached prompt blocks in `AgentSDKRunner.run()`, and
  arbitrary input to `WorkflowTaskMetadata.from_payload()`.
  `VerifiedWorkAuthorization.billing_mode` and ordinary autonomous authority
  kind expose their enforced literal vocabularies, while `parse_effort()`
  publishes return-type overloads.
- `product_config.gateway_product_id()` now reads `PRODUCT_ID` on every call.
  It is no longer LRU-cached, so consumers must not call
  `gateway_product_id.cache_clear()`.
- Dispatch applies the provider-request advertised-name snapshot before
  policy, schema validation, and interceptors for both local and MCP tools.
  A name absent from the snapshot returns `tool_not_advertised`; an advertised
  name with no live route remains `unknown_tool`, and a missing live local
  definition or input schema returns `tool_schema_unavailable`.
  (historical entry; runtime emits tool_schema_unavailable / tool_excluded rather than tool_not_advertised)
- Tool preparation, approval, redaction, retry eligibility, dispatch,
  settlement, and source extraction now derive from the exact registered
  local or MCP route. Child and resumed runs preserve the admitted route and
  provider-definition snapshots rather than rebuilding them from a live
  catalog.
- Autonomous execution is progress-bound: `timeout_seconds` remains accepted
  but no longer cancels LLM work, and the default concurrent background-task
  ceiling is six. Turn, token, budget, and event-gap limits remain active.
- Durable approval requests now carry `approval_reuse_mode` and an optional
  exact reuse key. Existing rows use the legacy path; registered requests
  disable reuse without a safe key and cannot turn one-time or mismatched
  grants into reusable authority.
- `run_agent` operation descriptions no longer include non-authoritative
  grant previews. When a host defers a local tool, `tool_not_advertised`
  identifies its loadable pack when exactly one pack owns it.
  (historical entry; runtime emits tool_schema_unavailable / tool_excluded rather than tool_not_advertised)
- The autonomous admission ledger is now the launch-nonce store with schema
  version 2. Its durable schema no longer embeds the transient launch-envelope
  audience, and the public store types and functions use `LaunchNonce*`
  names.
- Static type checkers now resolve the lazy root exports `create_agent`,
  `create_gateway_app`, `ChatRuntime`, `ChatTurnInputs`, `ChatTurnResult`,
  `GatewayServerConfig`, `RequestContext`, and `SessionExecutionPolicy`
  instead of treating them as `Any`; runtime lazy loading is unchanged.
- `PreparedBusinessModelChange.approval_id` is required, and dispatcher
  definition callbacks now return concrete lists of definition dictionaries.

### Fixed

- Terminal settlement now drains receipt, named-skill, and detach writes together
  under repeated cancellation without blocking other sessions. Learning receipts
  are acknowledged only after persisted success; error fallback appends failure
  history without discarding earlier durable records or staged evidence.
- Publish ordinary child settlements even when budget exhaustion or another
  terminal failure leaves no canonical content. Foreground and background
  completions preserve the execution reason and available evidence instead of
  losing the result to parent materialization.
- Durable multi-turn replay now keeps a tool batch's results together before
  source annotations. Interrupted native runs persist terminal error results
  for unanswered tool calls, including calls not yet dispatched, before
  releasing the session writer; attach recovery applies the same settlement.
- Source checkouts now report the adjacent `pyproject.toml` package version in
  health payloads; installed wheels continue to use distribution metadata.
- Autonomous event-channel JSON accepts shared, non-cyclic container objects
  while continuing to reject genuine circular references.
- Control-run message delivery resolves exactly one chat or autonomous owner,
  and another user's autonomous run remains indistinguishable from a missing
  run with a 404 response before payload, token-kind, or state checks.
- Autonomous `research_producer` children now receive their
  `RESEARCH_PRODUCER_*` settings, `LOCAL_GATEWAY_CONTROL_STATE_ROOT`, and the
  production claim-launcher `GATEWAY_URL`.
- Per-user Risk MCP calls receive only a positive Risk user id in `meta.user_id`;
  non-positive identities are omitted or refused in strict mode.
- Workspace-less parents can spawn and resume siblings without constructing
  `Path(None)`, and inline completion envelopes are published even when no
  durable workspace exists.
- Recoverable FMS judgment errors are no longer treated as terminal solely
  because their envelope also carries `gate_code=STOP`; bounded
  `error.data.got` details are preserved for the repair turn.
- MCP readiness now derives required tools only from configured transports
  and their actual `ListTools` exports. Optional or mode-specific classified
  tools no longer make a healthy runtime report an incomplete catalog.
- Claim-signing secret transfer now uses the portable non-inheritable
  `os.pipe()` contract, so autonomous claim launch works on macOS as well as
  Linux while exposing only the intended read descriptor to the child.
- Named child runs settle immediately from an accepted terminal tool result,
  preserve the deterministic projection across resume, and do not repeat the
  provider call after a later budget stop.
- Session-log inventory ignores foreign `.jsonl` files in a segment directory
  instead of rejecting every valid segment in that stream.

### Removed

- Removed the root and `agent_gateway.retry` exports `RetryConfig`,
  `classify_outcome`, and `run_autonomous_with_retry`, along with
  `SkillProfile.max_retries`. Autonomous and standalone skill runs are
  single-attempt; bounded retry remains at registered idempotent/read tool
  dispatch.
- Removed the replay-oriented MCP activation exports
  `MCP_SERVER_ACTIVATED_EVENT`, `ACTIVATION_SOURCE_STAGE_SCOPE`,
  `mcp_server_activated_event()`, and `fold_mcp_activations()`. Named-operation
  activation now returns the typed `RunAgentMcpActivationError` contract.
- Removed the retired `HANK_FORK_BUDGET_USD` and `HANK_FORK_MAX_TURNS`
  controls and their `DEFAULT_FORK_*`, `fork_budget_default()`, and
  `fork_max_turns()` exports.

## 0.17.4 (2026-08-21)

### Fixed

- Descriptor-confined directory walks on Linux now use lookup-only `O_PATH`
  descriptors for intermediate ancestors and retain a readable descriptor for
  the exact target. Signed v2 session-log storage therefore remains usable
  after child Landlock enforcement without granting directory-enumeration
  access to the storage root's ancestors or sibling streams.

## 0.17.3 (2026-08-21)

### Fixed

- Descriptor-bound v1 session-log inventory now preserves coherent historical
  telemetry lineage after an authorized physical-root relocation. Historical
  paths remain metadata only: the current file is still admitted and read by
  its bound descriptor, family and filename identity must match, active and
  rotated source IDs must be self-consistent, and conflicting lineage fails
  closed. V2 canonical paths remain physically exact.

## 0.17.2 (2026-08-20)

### Fixed

- Private-document erasure now invalidates the affected current session-log
  projections without deleting durable history or crossing owner boundaries.
- Autonomous canonical session logs can use a signed, descriptor-bound v2
  stream directory whose exact root is admitted to the child Landlock policy;
  the temporary `AGENT_SESSION_LOG_LAYOUT` choice remains `v1` in production
  until the v2 cutover is separately validated.
- Error-signal, telemetry, retention, workflow-erasure, and current-projection
  consumers now share descriptor-bound session-log inventory and fail closed on
  ambiguous metadata instead of following untrusted paths.

### Changed

- Added the dependency-neutral immutable operation-catalog projection used by
  new Gateway admissions; persisted execution snapshots remain authoritative
  for retry and resume.

## 0.17.1 (2026-08-20)

### Fixed

- Added an explicit application API-directory configuration for autonomous
  dispatch. Wheel-installed Gateway applications no longer derive the
  authoritative `user_identity.py` location or autonomous child working
  directory from the package's `site-packages` path.

## 0.17.0 (2026-08-20)

This is a pre-1.0 breaking-minor release. It describes the complete public
package delta from 0.16.2, not only the final release-preparation changes.

### Added

- Added explicit `WorkflowDeliverySpecV1` / `WorkflowDeliverySpecV2` and
  `DeliveryEnvelopeV1` / `DeliveryEnvelopeV2` construction models, shared
  version-tolerant readers, deterministic V2 preview models, and generated JSON
  Schema, TypeScript, and golden resources. Exact published output remains the
  authority behind every preview.
- Added typed selected-content and workflow-content paging contracts, including
  owner-bound read authorizations, integrity-checked cursors, Investment
  artifact views, and exact read recipes for parent and child runs.
- Added durable workflow continuation brackets, recorded `max_phases`, blocked
  boundary recovery, a single `WorkflowView`, typed recovery hints, and
  multi-valued evidence ports for tool-less operations that need upstream
  evidence.
- Added a platform tool catalog, capability resolver, execution identity, and
  declared capability requirements. Operation admission, dispatcher scope, and
  tool activation now project from those shared authorities.
- Added an append-only MCP activation fold, producer-owned `control-run-v1`
  lifecycle contract, and versioned `commercial-authority-v1` invalidation-feed
  contract as installed package resources.
- Added durable tool-dispatch source and outcome facts, mechanical settlement
  qualifiers, and child-evidence projection into the parent's citation
  registry. Child retrieval remains usable even when the child later fails;
  child computation is not promoted to parent retrieval evidence.

### Changed

- Workflow starts and settlements write only explicit V2 delivery contracts.
  Historical V1 records remain byte-exact and readable, but V1 is reader-only;
  missing, unknown, or cross-version envelopes fail closed. Unsettled V1 starts
  finish as typed delivery failures instead of reviving a V1 writer. Lifecycle
  readers accept outer session-log versions 1 and 2, while durable task rebuild
  remains version-2-only.
- `WorkflowResult` is now schema version 2.0 and composes the canonical
  `WorkflowView`. Failed or interrupted phases park at actionable boundaries;
  continuation, finish, authoring recovery, evidence, cost, and legal actions
  are projected consistently across API, CLI, attachment, and UI consumers.
- Named `run_agent` operations freeze the registered skill's finite budget in
  the execution snapshot and enforce it on initial execution and resume. Model
  input can no longer set or increase the hard budget. Trusted dispatcher
  interceptors propagate, in order and by identity, into delegated and resumed
  agents.
- Operation authority comes from catalog routes and declared capability
  requirements rather than inferred read effects, copied allowlists, or
  `data_requirements`. Unavailable operations are reported explicitly, and the
  advertised MCP surface and dispatcher allowlist derive from the same durable
  activation fold.
- Background-task registration and delivery acknowledgement are transactional.
  Active runs continue admitting tasks while results arrive; unread
  handle-shaped results retain their identity and receive one stop-boundary
  reminder. Notification renders and delivery nudges are durably observable.
  Expired sessions reject new use while already-owned workflow resources remain
  available until that work settles.
- Control-run active and terminal states now come from the producer-owned
  lifecycle table. Foreground interrupt issues an authoritative cancel,
  approval expiry is distinct from user denial, budget stops project as
  `budget_limited`, and autonomous terminal state and retention ownership no
  longer maintain competing state sets.
- Oversized tool results now preserve their typed structure while eliding bulk
  arrays, mappings, strings, or deep nesting in place. The former serialized
  byte-prefix and shallow scalar preview are removed.
- Final answers are no longer intercepted and rewritten by a runtime
  `FinalAnswerGuard`. Methodology, evidence requirements, and completion
  decisions are owned by admitted operations and their explicit contracts.
- Hosted model operations resolve the authenticated current-model identity and
  verify descriptor-relative artifact bytes. Hosted parent, child, resume, and
  autonomous schemas reject raw user/path selectors and expose categorical
  identities instead of server file locations. Producer-owned Edgar and Risk
  files remain behind their source services.

### Fixed

- Preserved session-owner identity across hosted and multi-user runner
  construction, dispatch, spend attribution, workbook tenancy, children, and
  resumes; ambiguous or mismatched identities fail closed.
- Routed SEC access through the canonical machine egress client and kept its
  machine configuration out of child environments.
- Made commercial authority invalidation consume an explicitly versioned feed
  with strict format parsing instead of relying on sibling-specific payload
  assumptions.
- Kept deterministic workflow delivery replay, content paging, notification
  settlement, task reconstruction, nested approvals, and cancellation coherent
  across restart and recovery seams.

### Removed

- Removed public exports `FixtureProvider`, `DataRequirement`,
  `RELAY_POLICY_DENIED_MESSAGE`, `RELAY_POLICY_DENIED_SUB_CODE`, and
  `resolve_denied_provenance`.
- Removed the caller-supplied `AgentRunner(final_answer_guard=...)` surface.
- Removed the development-only commercial contract verifier exports
  (`CONTRACT_FILES`, `MANIFEST_FILE`, `USAGE_V3_CONTRACT_FILES`,
  `USAGE_V3_MANIFEST_FILE`, `packaged_contract_directory`,
  `verify_contract_directory`, and `verify_usage_v3_contract_directory`) from
  `agent_gateway.commercial_contract`. The verifier now lives in the source
  checkout at `scripts/verify_commercial_contracts.py`; installed consumers
  should validate producer-owned manifests and use the packaged contract
  resources directly.
- Removed product-embedded fixture, development-mode, QA, market-scan,
  orchestration-dispatch, and Excel-relay runtime facades. Tests and product
  integrations must use their real provider, control-plane, or application
  boundaries.
- Removed legacy MCP configuration facades, copied live-tool views, inferred
  research-evidence capability, and the `data_requirements` skill vocabulary.

### Security and behavioral changes

- Non-owner MCP execution is deny-by-default for unknown tools, and canonical
  owner identity now scopes relay workbooks, model spend, dispatch authority,
  and persisted execution state.
- Hosted reads use bounded, no-follow, stable file access with digest checks;
  raw paths, stale producer modes, private extraction tools, and foreign source
  coordinates are refused before execution.
- Source, credential, approval, lifecycle, notification, and child-evidence
  facts are sanitized and durably bound at their producing boundaries rather
  than reconstructed from model-visible output.

### Breaking changes and migration

- Regenerate workflow clients for schema version 2.0 and read status, actions,
  recovery, evidence, and phase state from `WorkflowResult.view`. Continue to
  parse historical delivery records through the public V1/V2 reader unions;
  construct all new starts and envelopes with the explicit V2 classes.
- Replace `SkillProfile.data_requirements` with declared capability
  requirements. Tool-less fan-in operations must declare `evidence_ports`
  with an explicit cardinality floor and ceiling.
- Pass one resolved `DispatchIdentity`/`ExecutionIdentity` to new
  `ToolDispatcher` integrations, and derive operation tool scope through the
  platform capability resolver. Do not combine `identity=` with the retained
  separate compatibility inputs.
- Remove `max_budget_usd` from model-authored `run_agent` input. Set a finite
  budget on the registered named skill when a hard child budget is required.
- Replace removed fixture/dev/relay imports with test-owned fixtures or the real
  provider and application boundary. There is no runtime replacement for the
  retired final-answer guard.
- Required runtime dependencies are unchanged from 0.16.2. The `dev` extra and
  hashed development lock now include Matplotlib so code-execution plot capture
  is available to the package test suite.

## 0.16.2 (2026-08-14)

Completes the model-selection authority conformance work
(implementation-review items C1-C9 and the §3 sweep).

### Added

- The model registry and selection policy are now packaged
  `product-model-registry/v1` / `product-model-selection/v1` YAML artifacts
  parsed by strict typed loaders (unknown fields, duplicate mapping keys,
  missing required fields, and incoherent lifecycle combinations fail
  construction loudly) and admitted once at import. Deployment may select an
  alternative admitted artifact file via
  `AGENT_GATEWAY_MODEL_REGISTRY_FILE` / `AGENT_GATEWAY_MODEL_SELECTION_FILE`;
  full admission runs on whatever loads. Lifecycle states
  (`active`/`hidden`/`deprecated`/`disabled`/`revoked`) are authorable.
- Installed adapters declare their real protocol support through
  `ModelProvider.adapter_route_support()`; admission validates registry
  entries against installed declarations. Capabilities executed outside this
  package carry an explicit process designation; gateway-process resolvers
  refuse them with the typed `capability_externally_executed` code.
- Typed `capability_catalog_stale` refusal when a request's observed catalog
  revision is stale and its key is no longer eligible.

### Changed

- `inherit_parent` copies the whole parent binding (credential principal and
  reference, run mode, revisions) rather than reselecting credentials.
- Effort for an explicit selection without an effort falls to the capability
  policy effort, not the registry entry default.
- Selection refusals carry the current eligible model keys; the resolver
  enforces capability exposure (hidden models are refused as user choices).
- Server construction closes over the configured registry: gateway-executed
  entries must resolve installed adapters declaring their profile/route, or
  startup fails.

### Removed

- The hand-written `INITIAL_ADAPTER_ROUTE_SUPPORT` table (replaced by
  installed-adapter declarations; breaking for any consumer importing it).
- The xAI silent effort clamp: unsupported efforts now refuse instead of
  degrading.

### Fixed

- Usage outbox ships only current-schema payloads; pre-v3 rows dead-letter
  loudly. The schema gate covers the agent session log and batch registry.
- Fork admitted-task digest unified on the canonical definition; autonomous
  manifest bind writes are unconditional; the model preference store closes
  its sqlite handles; `easy.py` no longer encodes caller selection into
  policy revisions.

## 0.16.1 (2026-08-14)

### Fixed

- Preserved the tracked Canvas Kit authoring type bundle through the standalone
  dist and public-repository sync paths, so installed wheels include the
  component and formatter declarations required by `authoring_manifest()` and
  Canvas typechecking. Other runtime `node_modules` trees remain excluded.
- Saved model preferences on a model that is no longer eligible (deprecated,
  revoked, hidden, disallowed, or unsupported effort) now resolve the eligible
  capability default with a typed not-applied notice carrying the reason,
  instead of hard-refusing every turn in the session. The stored preference is
  never mutated or deleted.
- Session-log task events are now versioned (`EVENT_SCHEMA_VERSION` 2) and the
  registry rebuild loudly warn-skips pre-cutover or bind-less records instead
  of rebuilding them into resumable entries that fail late; durable task
  registration requires a capability bind receipt end to end.
- Excel dispatch (`mint_and_submit`, the orchestration route, and the
  autonomous `message_excel_agent` handler) now forwards stable
  `model_key`/`effort`/`catalog_revision` selection intent instead of silently
  discarding it, refuses raw `model` with the typed `chat_model_not_accepted`
  code before any grant is minted, and advertises the selection triple in the
  shared tool definition.

## 0.16.0 (2026-08-13)

This is a pre-1.0 breaking-minor release. It describes the complete package
delta from the immutable public source baseline
`aa74b5030384cd130118f6fd9293f2b13fd64bae`, not only the final release-prep
commits.

### Added

- Added canonical capability policy, model catalog, credential-handle, and
  `BoundCapabilityExecution` contracts, plus `GatewaySession`-owned identity
  and credential provenance for interactive, autonomous, cron, and node runs.
- Added portable compaction with provider-aware history normalization and
  durable, provenance-preserving summaries across live and resumed sessions.
- Added the Canvas artifact contract, validation/store/event pipeline, and the
  pinned TypeScript/esbuild build resources shipped in the wheel.
- Added durable child-agent and workflow delivery contracts, generated JSON
  Schema/TypeScript artifacts in `agent_workflow_contracts`, typed result and
  settlement materialization, idempotent journal replay, and parent-visible
  workflow evidence.
- Added owner-scoped control-plane admission, approval, readable-resource,
  cancellation, resume, and autonomous launch-envelope boundaries.

### Changed

- `run_autonomous()`, `run_autonomous_sync()`, `send_prompt()`, and
  `send_prompt_sync()` now consume one pre-resolved `BoundCapabilityExecution`;
  autonomous entry points additionally require an exact `GatewaySession`.
- `AgentRunner` now consumes a pre-resolved `BoundCapabilityExecution` instead
  of selecting provider, model, effort, transport, or credential material.
- OpenAI execution is Responses-API-only, targets the supported GPT-5.x model
  family, and requires `openai>=2.31.0`; durable history is fenced to the
  Responses epoch.
- MCP startup is explicit: inline or file-backed configuration requires a
  launcher-owned allowlist, and absent configuration no longer discovers an
  ambient file.
- SSE, terminal-state, and child-result handling now use typed final-state and
  `ChildReturn` contracts rather than interpreting transport completion as the
  workflow outcome.
- Role and owner authorization is fail closed across approval, dispatch,
  cancellation, persisted grants, and rehydration paths.

### Fixed

- Made parent-to-child message acknowledgement return the exact message
  identity and distinguish durable `accepted` delivery from in-memory
  `queued` delivery.
- Persisted parent-to-child message acceptance before inbox delivery, made
  exact message-ID replay idempotent without duplicate delivery, rejected
  reuse of an accepted message ID with different content, and restored
  accepted identities from the durable journal.
- Kept the generic gateway install and import independent of the optional
  Excel relay package while preserving exact typed restart admission handling
  in deployments that assemble the Excel capability.
- Preserved authority, run identity, usage, approval, compaction, and workflow
  evidence across retry, resume, reconstruction, cancellation, and terminal
  delivery seams.

### Removed

- Removed the public `ProviderResolver`, `ResolvedProvider`, and
  `sub_agent_default_model` selection surfaces.
- Removed the retired `runtime_auth_context`, `sub_agent_model_resolution`,
  `providers.openai_helpers`, and control-plane diligence-PR modules.
- Removed `emit_html_artifact`; product-facing rich output now uses Canvas.
- Removed ambient `~/.claude.json` MCP discovery and the deleted diligence-PR
  surface has no replacement.

### Security

- Capability, credential principal, owner, run, and tool authority are bound at
  trusted admission boundaries and revalidated fail closed at execution and
  recovery seams; secret-bearing values are kept out of child environments,
  logs, events, and durable public contracts.
- Security Wave 0 is `VERIFIED_NOT_VALIDATED`: automated and closest-local
  user-MCP verification passed, but no deployed live-provider journey was run.
  OpenAI's atomic Responses-epoch deployment remains an operational
  requirement, Canvas deployed build/toolchain validation is pending, and the
  orchestration product end-to-end journey remains open.

### Breaking changes and migration

- Replace `ProviderResolver` with `CapabilityProviderResolver` or the complete
  `CapabilityExecutionResolver`; replace `ResolvedProvider` with
  `BoundCapabilityExecution`.
- Replace split execution arguments with one `capability_execution`. Pass an
  exact `GatewaySession` to autonomous entry points.
- Replace raw model/provider defaults and copied allowlists with a
  `ProductModelRegistry`, `ProductModelSelectionPolicy`, and stable
  `model_key` intent. Call `CapabilityExecutionResolver.resolve()` once for a
  new execution or `materialize_bind()` for the exact durable receipt.
- Replace `runtime_auth_context` with `GatewaySession` credential provenance
  plus the bound execution snapshot.
- Replace `providers.openai_helpers` imports with
  `providers.openai_responses_helpers`, migrate supported OpenAI workloads to
  the Responses API and GPT-5.x, and upgrade the OpenAI extra to
  `openai>=2.31.0`.
- Replace HTML artifact emission with Canvas artifacts. There is no migration
  target for the removed diligence-PR API.
- Configure MCP servers explicitly and update SSE/child consumers to honor the
  typed `ChildReturn` and final-state contracts before upgrading.

## 0.15.13 (2026-07-15)

### Added

- Added finite positive, skill-only autonomous budget overrides across the
  control API and agents MCP, including spawned-command receipts, durable
  manifest persistence, status projection, rehydration, and resume.

### Fixed

- Armed direct autonomous CLI runs with the canonical durable approval store
  and allowed unattended dev runs to persist and execute policy-authorized
  exact plans while retaining fail-closed behavior for approval-gated tools.

## 0.15.12 (2026-07-15)

### Added

- Added autonomous, run-scoped recovery for oversized tool results. Capability-
  aware spill sets provide bounded `file_read`/`file_grep` projections for
  multiline and single-line payloads, while per-run budgets, no-clobber atomic
  publication, registry manifests, cross-process leases, and retention give
  artifact-backed and direct launches explicit lifecycle owners.
- Added approval presentation metadata that exposes exact planned changes and
  available Undo actions without changing the authoritative approval payload.

### Fixed

- Bound batch approvals to validated positive stage-run identity across SDK
  pending entries, session logs, projections, and control-plane resolution.
- Honored each approval's advertised expiry throughout the batch lifecycle and
  preserved terminal expiry and cancellation outcomes in typed events.
- Anchored the default approval database below the configured gateway user-data
  root so durable write state participates in the authoritative snapshot and
  migration boundary.

## 0.15.11 (2026-07-15)

### Fixed

- Kept durable planned-write approval waits outside the runner's generic tool
  timeout so the approval lifecycle owns expiry and returns an
  approval-specific outcome instead of cancelling exact-write execution as a
  generic `tool_timeout`.

## 0.15.10 (2026-07-15)

### Added

- Added a fail-closed, pre-spend corpus readiness gate for valuation-ready
  batch admission, retry, and force-rerun flows. Callers declare exact filing
  and transcript periods for every ticker; successful dispatches include the
  readiness proof, while invalid, incomplete, unavailable, and not-ready
  checks return typed errors before a batch run is acquired.
- Added optional sub-agent event observation and caller-supplied anonymous
  system-prompt templates without replacing the gateway's durable event log.

### Fixed

- Bound each authenticated batch dispatch's provider credentials to its own
  async task tree, rejected cross-provider fallback, and failed closed when a
  configured credential resolver cannot supply the dispatching user's
  credential.
- Surfaced missing provider credentials as explicit runner errors instead of
  silent stub turns, resolved control-plane routes across lazy nested routers,
  and preserved application state during batch-registry shutdown.
- Reconciled pending prepared BusinessModel changes with their exact approval
  lifecycle before retry and maintenance, including TTL precedence, lineage
  checks, and compare-and-swap conflict handling.

## 0.15.9 (2026-07-15)

### Fixed

- Required a fresh approval from the exact human owner for promotion-saga
  actions, preserving the approval constraint and reviewed-change identity
  through persistence, reopen, replacement, and lifecycle transitions.
- Prevented delegated or persistent grants, auto-approval, mismatched owners,
  and non-owner roles from satisfying owner-only promotion approval.
- Derived approval constraints from the trusted FMS action catalog and failed
  closed for unavailable, duplicate, or unsupported catalog definitions.

## 0.15.8 (2026-07-15)

### Fixed

- Preserved semantic workflow outcomes independently from execution termination
  and exposed both fields consistently through batch control responses.
- Closed approval-cancellation admission races by fencing new producers,
  aborting unpublished durable approvals, and cleaning notification,
  projection, and persistent-grant residue before cancellation completes.
- Kept exact-write BusinessModel authorization and recovery state intact through
  the approval-admission wrapper, including resume and failed-precommit paths.
- Made workflow budget reservations independent of profile import order by using
  explicit skill caps and a fixed per-stage fallback.
- Restored ambient import-time profile configuration after deterministic context
  rendering so introspection cannot leak its pinned environment into the process.

### Changed

- Enforced one canonical `agent` package identity across source checkouts and
  installed distributions, with lazy `agent.batch` exports and stricter guards
  against executable `api.agent` compatibility aliases.

## 0.15.4 (2026-07-08)

### Added

- Forwarded a stable code-execution work-dir environment variable into subprocess
  and Docker sandboxes, and collected bounded helper computation sidecars into
  terminal `code_execute` / `code_execute_status` results for citation minting.

## 0.15.3 (2026-06-19)

### Fixed

- Republished the dashboard artifact runtime registry in the PyPI wheel. The
  source package metadata already includes `agent_gateway/dashboard_artifact/*.json`;
  this release makes `dashboard_artifact/registry_description.json` available to
  installed `ai-agent-gateway` consumers and keeps the publish smoke reading it
  through `importlib.resources`.
- Deferred schema-backed dashboard QA imports so standalone wheel imports do not
  require the monorepo `schema` package unless the QA helpers are explicitly used.
- Honored skill-specific `max_tokens` budgets and typed excluded FMS writer
  blockers in the gateway runner path.
- Preserved rotated agent-session log ranges and hardened autonomous run
  lifecycle cleanup, rehydrated control-event replay, model-writer autonomous
  resume blocking, and Excel dispatch handling for non-live workbook sessions.
- Reported MCP startup diagnostics more clearly and kept `SkillProfile.provider`
  last to preserve positional-construction compatibility.

### Changed

- Extracted gateway streaming, MCP client config / OAuth storage / error /
  catalog / runtime, and tool-dispatcher source-pack helpers into smaller
  modules while preserving the public package surface.

## 0.15.2 (2026-06-15)

### Added — Tool-result spill to code-execution work dir (2026-06-03)

When a model-bound tool result exceeds the truncation cap
(`AGENT_GATEWAY_MAX_MODEL_TOOL_RESULT_CHARS`, default 60K), the full payload is now
written verbatim to the session's code-execution work dir (bind-mounted into the
sandbox) and the model receives a bare filename to read inside `code_execute` — so
large MCP/data-tool pulls skip the context round-trip. Automatic and universal
(every tool), complementing the per-tool opt-in `output="file"` mode.

- `AgentRunner` — new `code_execution_spill_dir_provider` constructor param.
  `_compact_model_tool_result_entry` now returns `(live_entry, durable_entry)`: the
  spill pointer lives only in the live in-memory entry, so the durable event-log
  copy stays pointer-free (no dangling reads on resume). Spill filename is a
  full-sanitized `{tool_name}_{tool_use_id}.{json|txt}`, written exclusive-create
  with a uuid retry; spill is best-effort (never breaks a turn) and skipped for
  error results.
- `code_execution.CodeExecutionBundle.ensure_work_dir` — exposed and lock-guarded
  so spill and `code_execute` share one work dir; sub-agents inherit the parent
  provider (with `approval_key_qualifier` propagated so their `code_execute`
  resolves a backend).
- `easy.py` runner construction passes the provider; app-layer consumers (e.g. the
  interactive runtime) do the same.
- Env kill-switch `AGENT_GATEWAY_SPILL_TRUNCATED_TOOL_RESULTS` (default on).

Spec: `docs/design/completed/tool-result-spill-to-code-exec-task.md` (Codex review PASS).
Live-verified: real model + gateway + FMP — a 232 KB `fmp_fetch` result spilled to
`fmp_fetch_<id>.json` and was read back in `code_execute` over the full 1,254 rows.

### Added — Agent Control Plane v1 (10 PRs + 1 fix, 2026-05-20 → 2026-05-28)

Channel-agnostic HTTP control surface under `/control/...` for skill discovery, run dispatch (chat + autonomous), monitoring, schedule management, approval handling, and artifact browsing. The TUI (and future Telegram + Excel add-in tab) consume this surface; agents-mcp's autonomous tools (`agent_run_start/status/wait/logs/cancel`) become HTTP relays to the same endpoints (Claude's behavior unchanged).

**New endpoint families:**
- `POST /control/session` — mints a lightweight `kind="control"` session JWT from a channel-bound API key (15-min default TTL).
- `GET /control/health` — returns `{status, version, endpoints}`; emits `X-Control-Plane-Version: 1` response header on all `/control/*` responses.
- `GET /control/skills`, `GET /control/skills/:name` — read-only catalog of frontmatter + resolved body (excludes `catalog: false`).
- `POST /control/runs` — discriminated dispatch for chat or autonomous runs (returns `ChatDispatchResponse` with new chat-session token, or `AutonomousDispatchResponse` with `task_id`).
- `POST /control/runs/:id/messages` — chat continuation.
- `GET /control/runs`, `GET /control/runs/:id`, `GET /control/runs/:id/logs`, `DELETE /control/runs/:id` — unified read + cancel across chat and autonomous.
- `GET /control/events` — unified SSE stream subscribing to the new `UserEventBus`; replays per-run buffered events on attach.
- `GET /control/schedules`, `:name`, `:name/logs`, `POST`, `PUT :name/enabled`, `DELETE :name?confirm=true` — full schedule CRUD across launchd + jobs-mcp backends (operator-global scope).
- `GET /control/approvals`, `POST /control/runs/:run_id/approvals/:approval_id` — list + path-scoped resolve over the shipped F131 `ApprovalRequestStore`.
- `GET /control/artifacts` — cross-cutting recent artifact list across all skills (capped at 50, filterable by ticker + skill).

**Internal additions:**
- `agent_gateway.session.GatewaySession.kind` — `"chat" | "control"` discriminator. `SessionStore.create_session(..., ttl_seconds=N)` per-session TTL override.
- `agent_gateway.event_log.UserEventBus` — in-process per-user pub/sub with per-session ordering, bounded 1000-event subscriber queues (oldest-drop with `events_dropped` sentinel), per-run replay buffer (5000 events keyed by `(user_id, control_run_id)`, 60s grace after run termination), shielded `BackgroundTask` cleanup.
- `agent_gateway.session_event_history.SessionEventHistory` — append-only bounded 5000-event retention attached to `GatewaySession`; survives across chat turns until session expiry. Distinct from per-stream `EventLog`.
- `agent_gateway.autonomous_runner` (relocated from `mcp_servers/agents_mcp/subprocess_runner.py`) — gateway-owned `AutonomousRegistry` with per-user identity (`user_id`, `user_email`, `events_path`, `control_run_id` on `AutonomousTask`). Eager-tail tail task on spawn; events written to `{task_id}.events.jsonl` by the child runner and published into `UserEventBus`.
- `agent_gateway.approvals._record_vote_and_unblock` — shared helper extracted from `/chat/tool-approval`; called by both the legacy chat path and the new control-plane endpoint. Role-class precheck via `ApprovalPolicy.role_authorized_for_class` gated to approvals only (denials/cancellations skip the check so low-role users can cancel `irreversible`-class held approvals).
- `_dispatch_chat_turn()` non-ASGI helper extracted from the `/chat` handler; both `/chat` and `POST /control/runs {kind:"chat"}` call it. Stream-lifecycle (`stream_active` flag) managed inside the helper with `try/finally`.

### Changed

- Existing `/artifacts/{ticker}/{skill}/...` and `/letters/...` endpoints now accept **bearer JWT OR signed-claim** auth via a shared `_artifact_auth_dependency` (bearer-first; signed-claim only when no `Authorization` header is present). Existing signed-claim callers continue to work unchanged.
- `agents-mcp` autonomous tools (`agent_run_start/status/wait/logs/cancel`) — internal cutover to HTTP relays against the control plane. Claude-facing behavior unchanged (`agent_run_start` still returns `task_id` etc.).
- `mcp_servers/agents_mcp/subprocess_runner.py` — DELETED (logic relocated to `packages/agent-gateway/agent_gateway/autonomous_runner.py`).
- `/chat/tool-approval` handler refactored to call the shared `_record_vote_and_unblock` helper; role-class precheck added (strictly more restrictive on approvals; unchanged on denials).
- `tui` channel added to `GATEWAY_USER_KEYS` v2 channel taxonomy. Wired through channel registry, credential resolver, `WEB_TOOL_CHANNELS`, agents-mcp validator, and chat_costs attribution. The follow-up `sk_henry_tui_<token>` SSM entries were provisioned for dev and prod on 2026-05-30.

### Fixed

- **Autonomous subprocess boot regression.** PR6 declared `from mcp_servers.scheduler_mcp import server` and `from investment_tools.jobs import api` at module top in `control_plane/schedules.py`. The autonomous child (`python -m agent.autonomous`) transitively imports the gateway code chain and hit `ModuleNotFoundError` because `mcp_servers` isn't on the child's restricted `PYTHONPATH`. Fix: convert both to `@functools.cache` lazy module-level getters (`_scheduler_mcp()` / `_jobs_api()`); schedule endpoints lazy-load on first call (gateway has the modules on path); other consumers can import `control_plane/schedules.py` without triggering the chain.

### Spec / docs

- `docs/design/completed/agent-control-plane-spec.md` — round 8 CODEX PASS.
- `docs/design/completed/agent-control-plane-impl-plan.md` — round 8 CODEX PASS.
- `docs/design/completed/skill-run-id-rename-spec.md` — round 2 CODEX PASS. Renamed demo-surface's per-skill-invocation `run_id` field to `skill_run_id` (frees the unqualified `run_id` for the control plane outer Run ID).
- `docs/design/completed/schedules-lazy-imports-task.md` — round 2 CODEX PASS. Lazy-imports fix for PR6 autonomous subprocess boot regression.

## 0.15.0

### Added

- **Typed event contract for skill-framework runs.** New module
  `agent_gateway.events` exports `SkillRunStartedEvent`, `ArtifactReadyEvent`,
  `AggregateReadyEvent`, `ArtifactFailedEvent`, and `ArtifactUnavailableEvent`;
  structured skill results flow as `skill_result_captured` wire events. All carry
  `run_id` correlation except `ArtifactUnavailableEvent` (renderer-side only, no
  skill run). Re-exported from `agent_gateway` top-level. Spec:
  `docs/design/demo-surface-spec.md` §2.3.
- **Artifact read API.** Four new GET endpoints serving artifact JSON sidecars
  and `.docx` binaries from per-user workspace storage:
  - `/api/artifacts/{ticker}/{skill}/latest`
  - `/api/artifacts/{ticker}/{skill}/{artifact_id}`
  - `/api/artifacts/{ticker}`
  - `/api/letters/{ticker}/{artifact_id}`

  Signed-claim auth (reuses the credentials-resolver verifier). Path safety:
  rejects `..`-traversal (raw and URL-encoded), symlink escape, and
  cross-user access (returns 404 not 403 to avoid info-leak). Read-only —
  server-side materialization writes the files. Spec:
  `docs/design/demo-surface-spec.md` §2.5.
- **`/chat/init` now returns `user_id: str`** on `ChatInitResponse`, populated
  from the credentials-resolver-resolved user_id. Lets consumers thread the
  resolved identity onto subsequent `/chat` calls (fixes `cross_user_reuse`
  for consumers that proxy chat). Spec:
  `docs/design/theme-a-user-claim-spec.md` §4.

### Changed

- **BREAKING (CORS):** Default CORS `allow_headers` no longer includes
  `X-MCP-Secret`. Consumers that relied on browser clients sending this
  header must either re-add it in their own CORS config or migrate to JWT
  auth via `/api/chat/init`.
- Internal `code_execution` env-var denylist swapped from `EXCEL_MCP_SECRET`
  to `EXCEL_MCP_API_KEY` + `ADDIN_DISPATCH_API_KEY` to match the new auth
  model.

### Docs

- Polished gateway built-in tool docstrings.

## 0.14.1

### Changed

- Propagated parent user identity through framework sub-agent handler dispatchers and sub-sessions.

## 0.14.0

### Added

- Added `Session.channel` / `GatewaySession.channel` and `Session.is_public` / `GatewaySession.is_public` for server-derived channel binding.
- Added `GatewayServerConfig.on_session_created(session, api_key, request)` so deployments can validate or enrich newly-created sessions before a token is issued.
- Added `ChatInitRequest` BYOK fields: `anthropic_auth_mode`, `anthropic_api_key`, and `anthropic_auth_token`.
- Added `channel` and `is_public` JWT claims. Tokens issued before 0.14.0 remain valid and decode with `channel=None` and `is_public=False`.

### Changed

- BREAKING: `CredentialsResolver` now returns `Awaitable[ResolverResult(user_id, channel, auth_config)]` instead of `Awaitable[AuthConfig]`. Resolver implementations now own session identity and channel selection. `finance_cli` and `risk_module` consumers must migrate before adopting 0.14.0.
