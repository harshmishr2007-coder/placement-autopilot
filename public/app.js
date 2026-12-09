(() => {
  "use strict";

  const EVENT_META = {
    run_started: { icon: "▶", label: "Run started" },
    plan: { icon: "◆", label: "Plan" },
    tool_call: { icon: "⚙", label: "Tool call" },
    tool_result: { icon: "↳", label: "Tool result" },
    draft_completed: { icon: "✎", label: "Draft completed" },
    critic_score: { icon: "★", label: "Critic score" },
    revision: { icon: "↻", label: "Revision" },
    replan: { icon: "⏱", label: "Re-plan" },
    retry: { icon: "⏳", label: "Retry" },
    fallback: { icon: "⇄", label: "Model fallback" },
    awaiting_approval: { icon: "⏸", label: "Awaiting approval" },
    approved: { icon: "✓", label: "Approved" },
    rejected: { icon: "✕", label: "Rejected" },
    run_completed: { icon: "✓", label: "Run completed" },
    error: { icon: "!", label: "Error" },
  };

  const EMPTY_RESULTS = {
    brief: "Company brief will appear here once generated.",
    resume: "Tailored resume summary will appear here once generated.",
    email: "Cover email draft will appear here once generated.",
    plan: "Preparation plan will appear here once generated.",
  };

  const elements = {
    runForm: document.getElementById("run-form"),
    jobUrl: document.getElementById("job-url"),
    jobDescription: document.getElementById("job-description"),
    resumeText: document.getElementById("resume-text"),
    runBtn: document.getElementById("run-btn"),
    deadlineDays: document.getElementById("deadline-days"),
    updateBtn: document.getElementById("update-btn"),
    errorBanner: document.getElementById("error-banner"),
    errorMessage: document.getElementById("error-message"),
    runStatusBadge: document.getElementById("run-status-badge"),
    runStatusText: document.getElementById("run-status-text"),
    traceEmpty: document.getElementById("trace-empty"),
    traceList: document.getElementById("trace-list"),
    traceCount: document.getElementById("trace-count"),
    criticScoreBadge: document.getElementById("critic-score-badge"),
    criticScoreText: document.getElementById("critic-score-text"),
    emailStatusBadge: document.getElementById("email-status-badge"),
    emailStatusText: document.getElementById("email-status-text"),
    approveBtn: document.getElementById("approve-btn"),
    tabs: Array.from(document.querySelectorAll('[role="tab"]')),
    panels: Array.from(document.querySelectorAll('[role="tabpanel"]')),
    contentBrief: document.getElementById("content-brief"),
    contentResume: document.getElementById("content-resume"),
    contentEmail: document.getElementById("content-email"),
    contentPlan: document.getElementById("content-plan"),
  };

  const state = {
    runId: null,
    jobUrl: "",
    deliverables: null,
    isRunning: false,
    emailApproved: false,
    hasEmailDraft: false,
    eventCount: 0,
  };

  function showError(message) {
    elements.errorMessage.textContent = message;
    elements.errorBanner.hidden = false;
  }

  function clearError() {
    elements.errorMessage.textContent = "";
    elements.errorBanner.hidden = true;
  }

  function setRunStatus(kind, label) {
    const iconMap = {
      idle: "●",
      running: "◐",
      approved: "✓",
      error: "!",
    };
    elements.runStatusBadge.className = "badge badge-" + kind;
    const iconEl = elements.runStatusBadge.querySelector(".status-icon");
    if (iconEl) {
      iconEl.textContent = iconMap[kind] || "●";
    }
    elements.runStatusText.textContent = label;
  }

  function syncUpdateButton() {
    const ready = Boolean(
      !state.isRunning &&
      state.deliverables &&
      state.deliverables.company_brief &&
      state.deliverables.tailored_resume_summary &&
      state.deliverables.cover_email_draft &&
      state.deliverables.prep_plan
    );
    elements.updateBtn.disabled = !ready;
  }

  function setRunning(active, label) {
    state.isRunning = active;
    elements.runBtn.disabled = active;
    syncUpdateButton();
    if (active) {
      elements.runBtn.setAttribute("aria-busy", "true");
      elements.runBtn.textContent = label || "Running agent…";
      setRunStatus("running", "Running");
    } else {
      elements.runBtn.removeAttribute("aria-busy");
      elements.runBtn.textContent = "Run agent";
    }
  }

  function setEmailDraftStatus(approved) {
    state.emailApproved = approved;
    const iconEl = elements.emailStatusBadge.querySelector(".status-icon");
    if (approved) {
      elements.emailStatusBadge.className = "badge badge-approved";
      if (iconEl) iconEl.textContent = "✓";
      elements.emailStatusText.textContent = "Approved";
      elements.approveBtn.textContent = "Email approved";
      elements.approveBtn.disabled = true;
    } else {
      elements.emailStatusBadge.className = "badge badge-draft";
      if (iconEl) iconEl.textContent = "○";
      elements.emailStatusText.textContent = "Draft, not approved";
      elements.approveBtn.textContent = "Approve email";
      elements.approveBtn.disabled = !state.hasEmailDraft;
    }
  }

  function setDeliverable(el, value, fallback) {
    const hasValue = typeof value === "string" && value.trim().length > 0;
    el.textContent = hasValue ? value : fallback;
    el.classList.toggle("is-empty", !hasValue);
  }

  function applyDeliverables(deliverables) {
    if (!deliverables || typeof deliverables !== "object") return;
    state.deliverables = {
      company_brief: deliverables.company_brief || (state.deliverables && state.deliverables.company_brief) || "",
      tailored_resume_summary:
        deliverables.tailored_resume_summary ||
        (state.deliverables && state.deliverables.tailored_resume_summary) ||
        "",
      cover_email_draft:
        deliverables.cover_email_draft || (state.deliverables && state.deliverables.cover_email_draft) || "",
      prep_plan: deliverables.prep_plan || (state.deliverables && state.deliverables.prep_plan) || "",
    };
    setDeliverable(elements.contentBrief, state.deliverables.company_brief, EMPTY_RESULTS.brief);
    setDeliverable(elements.contentResume, state.deliverables.tailored_resume_summary, EMPTY_RESULTS.resume);
    setDeliverable(elements.contentEmail, state.deliverables.cover_email_draft, EMPTY_RESULTS.email);
    setDeliverable(elements.contentPlan, state.deliverables.prep_plan, EMPTY_RESULTS.plan);

    if (state.deliverables.cover_email_draft.trim()) {
      state.hasEmailDraft = true;
      if (!state.emailApproved) {
        elements.approveBtn.disabled = false;
      }
    }
    syncUpdateButton();
  }

  function setCriticScoreBadge(data) {
    if (!data || typeof data.score !== "number") {
      elements.criticScoreBadge.hidden = true;
      elements.criticScoreText.textContent = "Critic: --/10";
      return;
    }
    elements.criticScoreBadge.hidden = false;
    const passed = data.score >= 7;
    elements.criticScoreBadge.className = "badge " + (passed ? "badge-approved" : "badge-draft");
    if (data.after_revision && typeof data.previous_score === "number") {
      elements.criticScoreText.textContent =
        "Critic: " + data.score + "/10 (revised from " + data.previous_score + "/10)";
    } else {
      elements.criticScoreText.textContent = "Critic: " + data.score + "/10";
    }
  }

  function resetRunOutput() {
    state.runId = null;
    state.deliverables = null;
    state.hasEmailDraft = false;
    state.eventCount = 0;
    elements.traceList.textContent = "";
    elements.traceEmpty.hidden = false;
    elements.traceCount.textContent = "0 events";
    setCriticScoreBadge(null);
    setDeliverable(elements.contentBrief, "", EMPTY_RESULTS.brief);
    setDeliverable(elements.contentResume, "", EMPTY_RESULTS.resume);
    setDeliverable(elements.contentEmail, "", EMPTY_RESULTS.email);
    setDeliverable(elements.contentPlan, "", EMPTY_RESULTS.plan);
    setEmailDraftStatus(false);
    syncUpdateButton();
  }

  function formatTimestamp(isoString) {
    if (!isoString) return "";
    const parsed = new Date(isoString);
    if (Number.isNaN(parsed.getTime())) return isoString;
    return parsed.toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function summarizeEvent(eventType, data) {
    if (!data || typeof data !== "object") return "";
    switch (eventType) {
      case "run_started":
        return "Model: " + (data.model || "") + " | Deadline: " + (data.deadline_days || 5) + " days";
      case "plan":
        return data.message || "";
      case "tool_call": {
        const argsText = data.args ? JSON.stringify(data.args) : "";
        return (data.tool || "tool") + "(" + argsText.slice(0, 180) + (argsText.length > 180 ? "…" : "") + ")";
      }
      case "tool_result": {
        const res = data.result || {};
        if (res.error) return (data.tool || "tool") + " error: " + res.error;
        if (data.tool === "read_page") {
          return "Read " + (res.title || res.url || "page") + " (" + (res.bytes_read || 0) + " bytes)";
        }
        if (data.tool === "search_web") {
          return 'Search "' + (res.query || "") + '" returned ' + (res.result_count || 0) + " results";
        }
        if (data.tool === "save_output") {
          return "Saved " + (res.name || "output");
        }
        if (data.tool === "finish") {
          return "Research complete; drafting deliverables";
        }
        return JSON.stringify(res);
      }
      case "critic_score": {
        const weaknesses = Array.isArray(data.weaknesses) && data.weaknesses.length
          ? " | Weaknesses: " + data.weaknesses.join("; ")
          : "";
        if (data.after_revision && typeof data.previous_score === "number") {
          return "Revised score: " + data.score + "/10 (was " + data.previous_score + "/10)" + weaknesses;
        }
        return "Score: " + data.score + "/10" + weaknesses;
      }
      case "revision":
        return "Revised deliverables after critic score " + data.previous_score + "/10";
      case "replan":
        return "Updated plan to " + data.new_deadline_days + " days (" + (data.phase || "live") + ")";
      case "retry":
      case "fallback":
        return data.message || "";
      case "draft_completed":
        return data.forced_at_max_steps ? "Draft synthesized at max step limit" : "Initial draft completed";
      case "run_completed":
        return "Completed (" + (data.status || "done") + ")";
      case "approved":
        return "Email approved by user";
      case "error":
        return data.error || "Unknown agent error";
      default:
        return JSON.stringify(data);
    }
  }

  function appendTraceEvent(eventType, payload) {
    const meta = EVENT_META[eventType] || { icon: "•", label: eventType };
    const data = payload && payload.data ? payload.data : {};

    elements.traceEmpty.hidden = true;
    state.eventCount += 1;
    elements.traceCount.textContent = state.eventCount + (state.eventCount === 1 ? " event" : " events");

    const item = document.createElement("li");
    item.className = "trace-item trace-item--" + eventType;

    const header = document.createElement("div");
    header.className = "trace-meta";

    const typeSpan = document.createElement("span");
    typeSpan.className = "trace-type";

    const iconSpan = document.createElement("span");
    iconSpan.className = "status-icon";
    iconSpan.setAttribute("aria-hidden", "true");
    iconSpan.textContent = meta.icon;

    const labelSpan = document.createElement("span");
    labelSpan.textContent = meta.label;

    typeSpan.appendChild(iconSpan);
    typeSpan.appendChild(labelSpan);

    const timeEl = document.createElement("time");
    timeEl.className = "trace-time";
    if (payload && payload.timestamp) {
      timeEl.setAttribute("datetime", payload.timestamp);
    }
    timeEl.textContent = formatTimestamp(payload && payload.timestamp);

    header.appendChild(typeSpan);
    header.appendChild(timeEl);
    item.appendChild(header);

    const detailText = summarizeEvent(eventType, data);
    if (detailText) {
      const detailEl = document.createElement("p");
      detailEl.className = "trace-detail";
      detailEl.textContent = detailText;
      item.appendChild(detailEl);
    }

    elements.traceList.appendChild(item);
    elements.traceList.scrollTop = elements.traceList.scrollHeight;
  }

  function handleStreamEvent(eventType, payload) {
    if (payload && payload.run_id && !state.runId) {
      state.runId = payload.run_id;
    }

    appendTraceEvent(eventType, payload);
    const data = payload && payload.data ? payload.data : {};

    if (eventType === "draft_completed" || eventType === "revision" || eventType === "run_completed") {
      if (data.deliverables) {
        applyDeliverables(data.deliverables);
      }
      if (eventType === "run_completed" && data.critic) {
        setCriticScoreBadge(data.critic);
      }
    } else if (eventType === "critic_score") {
      setCriticScoreBadge(data);
    } else if (eventType === "replan") {
      if (data.deliverables) {
        applyDeliverables(data.deliverables);
      } else if (typeof data.prep_plan === "string") {
        applyDeliverables({ prep_plan: data.prep_plan });
      }
    } else if (eventType === "approved") {
      setEmailDraftStatus(true);
    } else if (eventType === "error") {
      if (data.partial_deliverables) {
        applyDeliverables(data.partial_deliverables);
      }
      showError(data.error || "Agent run failed.");
      setRunStatus("error", "Failed");
    }

    if (eventType === "run_completed") {
      setRunStatus("approved", "Completed");
    }
  }

  function parseSseBlock(block) {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];

    for (const line of lines) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return null;
    const rawData = dataLines.join("\n");
    return { eventName, payload: JSON.parse(rawData) };
  }

  async function extractErrorDetail(response) {
    try {
      const body = await response.json();
      if (typeof body.detail === "string") return body.detail;
      if (Array.isArray(body.detail) && body.detail[0] && body.detail[0].msg) {
        return body.detail[0].msg;
      }
    } catch (_err) {
      // Ignore JSON parsing failure and fall back to status text.
    }
    return "Request failed with status " + response.status;
  }

  async function readSseResponse(response) {
    if (!response.ok) {
      throw new Error(await extractErrorDetail(response));
    }
    const headerRunId = response.headers.get("X-Run-ID");
    if (headerRunId) {
      state.runId = headerRunId;
    }
    if (!response.body) {
      throw new Error("Streaming response body is unavailable.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || "";

      for (const block of parts) {
        if (!block.trim()) continue;
        const parsed = parseSseBlock(block);
        if (parsed) {
          handleStreamEvent(parsed.eventName, parsed.payload);
        }
      }
    }

    if (buffer.trim()) {
      const parsed = parseSseBlock(buffer);
      if (parsed) {
        handleStreamEvent(parsed.eventName, parsed.payload);
      }
    }
  }

  async function handleRunSubmit(event) {
    event.preventDefault();
    clearError();

    const jobUrl = elements.jobUrl.value.trim();
    const jobDescription = elements.jobDescription ? elements.jobDescription.value.trim() : "";
    const resumeText = elements.resumeText.value.trim();
    const deadlineDays = Number.parseInt(elements.deadlineDays.value, 10) || 5;

    if (!jobUrl || !/^https?:\/\//i.test(jobUrl) || jobUrl.length > 2000) {
      showError("Please enter a valid public http:// or https:// job posting URL (max 2000 characters).");
      elements.jobUrl.focus();
      return;
    }
    if (jobDescription.length > 6000) {
      showError("Job description text must be at most 6000 characters.");
      elements.jobDescription.focus();
      return;
    }
    if (resumeText.length < 10 || resumeText.length > 8000) {
      showError("Please provide between 10 and 8000 characters of resume text.");
      elements.resumeText.focus();
      return;
    }
    if (deadlineDays < 1 || deadlineDays > 90) {
      showError("Deadline days must be between 1 and 90.");
      elements.deadlineDays.focus();
      return;
    }

    resetRunOutput();
    state.jobUrl = jobUrl;
    setRunning(true, "Running agent…");

    try {
      const response = await fetch("/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_url: jobUrl,
          job_description: jobDescription,
          resume_text: resumeText,
          deadline_days: deadlineDays,
        }),
      });
      await readSseResponse(response);
    } catch (err) {
      showError(err instanceof Error ? err.message : "Failed to run agent.");
      setRunStatus("error", "Error");
    } finally {
      setRunning(false);
    }
  }

  async function handleUpdateDeadline() {
    clearError();
    if (state.isRunning || !state.deliverables || !state.jobUrl) {
      return;
    }

    const days = Number.parseInt(elements.deadlineDays.value, 10);
    if (Number.isNaN(days) || days < 1 || days > 90) {
      showError("Deadline days must be between 1 and 90.");
      elements.deadlineDays.focus();
      return;
    }

    setRunning(true, "Updating plan…");
    try {
      const response = await fetch("/update", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          run_id: state.runId,
          job_url: state.jobUrl,
          deadline_days: days,
          deliverables: state.deliverables,
        }),
      });
      await readSseResponse(response);
    } catch (err) {
      showError(err instanceof Error ? err.message : "Failed to update deadline.");
      setRunStatus("error", "Error");
    } finally {
      setRunning(false);
    }
  }

  function handleApproveEmail() {
    clearError();
    if (!state.hasEmailDraft || state.emailApproved) {
      return;
    }
    setEmailDraftStatus(true);
    appendTraceEvent("approved", {
      timestamp: new Date().toISOString(),
      data: { approved: true },
    });
  }

  function activateTab(nextTab, moveFocus) {
    const targetId = nextTab.getAttribute("aria-controls");
    for (const tab of elements.tabs) {
      const isSelected = tab === nextTab;
      tab.setAttribute("aria-selected", String(isSelected));
      tab.setAttribute("tabindex", isSelected ? "0" : "-1");
    }
    for (const panel of elements.panels) {
      panel.hidden = panel.id !== targetId;
    }
    if (moveFocus) {
      nextTab.focus();
    }
  }

  function handleTabKeydown(event) {
    const currentIndex = elements.tabs.indexOf(event.currentTarget);
    if (currentIndex === -1) return;

    let nextIndex = null;
    if (event.key === "ArrowRight") {
      nextIndex = (currentIndex + 1) % elements.tabs.length;
    } else if (event.key === "ArrowLeft") {
      nextIndex = (currentIndex - 1 + elements.tabs.length) % elements.tabs.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = elements.tabs.length - 1;
    }

    if (nextIndex !== null) {
      event.preventDefault();
      activateTab(elements.tabs[nextIndex], true);
    }
  }

  elements.runForm.addEventListener("submit", handleRunSubmit);
  elements.updateBtn.addEventListener("click", handleUpdateDeadline);
  elements.approveBtn.addEventListener("click", handleApproveEmail);

  for (const tab of elements.tabs) {
    tab.addEventListener("click", () => activateTab(tab, false));
    tab.addEventListener("keydown", handleTabKeydown);
  }
})();
