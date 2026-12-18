"use client";

import { useState, type FormEvent } from "react";
import { ScheduleOutput } from "@/components/schedule-output";
import {
  isPlannerApiResponse,
  type PlannerInput,
  type PlannerPreferences,
  type PlannerSchedule,
  type PlannerTask,
} from "@/planner-types";

type AvailabilityBlock = {
  id: string;
  start: string;
  end: string;
};

type PlanningState =
  | "empty"
  | "loading"
  | "success"
  | "infeasible"
  | "error";

function formatDuration(minutes: number) {
  const hours = Math.floor(minutes / 60);
  const remainingMinutes = minutes % 60;

  return [
    hours ? `${hours}h` : "",
    remainingMinutes ? `${remainingMinutes}m` : "",
  ]
    .filter(Boolean)
    .join(" ");
}

function formatStudyTime(minutes: number, unit: "minutes" | "hours") {
  return unit === "hours"
    ? String(Number((minutes / 60).toFixed(4)))
    : String(minutes);
}

function formatDate(date: string) {
  return new Date(`${date}T00:00:00`).toLocaleDateString(
    "en-US",
    {
      weekday: "short",
      month: "short",
      day: "numeric",
      year: "numeric",
    },
  );
}

function formatDateTime(dateTime: string) {
  return new Date(dateTime).toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function formatTime(time: string) {
  const [hour, minute] = time.split(":").map(Number);
  const period = hour >= 12 ? "PM" : "AM";

  return `${hour % 12 || 12}:${String(minute).padStart(
    2,
    "0",
  )} ${period}`;
}

function toApiDateTime(date: string, time: string) {
  return `${date}T${time}:00`;
}

function formatAvailabilityDates(start: string, end: string) {
  const startDate = start.slice(0, 10);
  const endDate = end.slice(0, 10);

  return startDate === endDate
    ? formatDate(startDate)
    : `${formatDate(startDate)} – ${formatDate(endDate)}`;
}

export function StudyPlanner() {
  const [tasks, setTasks] = useState<PlannerTask[]>([]);
  const [availability, setAvailability] = useState<
    AvailabilityBlock[]
  >([]);

  const [taskName, setTaskName] = useState("");
  const [taskCourse, setTaskCourse] = useState("");
  const [taskDeadline, setTaskDeadline] = useState("");
  const [taskStudyTime, setTaskStudyTime] = useState("60");
  const [taskTimeUnit, setTaskTimeUnit] = useState<"minutes" | "hours">(
    "minutes",
  );
  const [taskPriority, setTaskPriority] = useState("2");
  const [taskError, setTaskError] = useState("");
  const [editingTaskId, setEditingTaskId] = useState<string | null>(null);

  const [availabilityStartDate, setAvailabilityStartDate] =
    useState("");
  const [availabilityEndDate, setAvailabilityEndDate] =
    useState("");
  const [availabilityStart, setAvailabilityStart] =
    useState("09:00");
  const [availabilityEnd, setAvailabilityEnd] =
    useState("11:00");
  const [availabilityError, setAvailabilityError] =
    useState("");

  const [editingAvailabilityId, setEditingAvailabilityId] =
    useState<string | null>(null);

  const [plannerError, setPlannerError] = useState("");

  const [studyPeriod, setStudyPeriod] = useState<
    PlannerPreferences["study_period"]
  >("any");

  const [sessionMinutes, setSessionMinutes] = useState("");
  const [minBreakMinutes, setMinBreakMinutes] =
    useState("0");
  const [spreadAcrossDays, setSpreadAcrossDays] =
    useState(false);

  const [planningState, setPlanningState] =
    useState<PlanningState>("empty");
  const [isGenerating, setIsGenerating] = useState(false);
  const [planningMessage, setPlanningMessage] =
    useState("");
  const [schedule, setSchedule] =
    useState<PlannerSchedule | null>(null);
  const [scheduledTasks, setScheduledTasks] = useState<
    PlannerTask[]
  >([]);

  function clearSchedule() {
    if (isGenerating) return;

    setPlanningState("empty");
    setPlanningMessage("");
    setSchedule(null);
    setScheduledTasks([]);
  }

  function resetTaskForm() {
    setEditingTaskId(null);
    setTaskName("");
    setTaskCourse("");
    setTaskDeadline("");
    setTaskStudyTime("60");
    setTaskTimeUnit("minutes");
    setTaskPriority("2");
    setTaskError("");
  }

  function editTask(task: PlannerTask) {
    setEditingTaskId(task.id);
    setTaskName(task.name);
    setTaskCourse(task.course ?? "");
    setTaskDeadline(task.deadline.slice(0, 16));
    setTaskStudyTime(
      formatStudyTime(task.estimated_minutes, taskTimeUnit),
    );
    setTaskPriority(String(task.priority));
    setTaskError("");
    clearSchedule();
  }

  function addTask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const name = taskName.trim();
    const studyTime = Number(taskStudyTime);
    const minutes = Math.round(
      studyTime * (taskTimeUnit === "hours" ? 60 : 1),
    );
    const priority = Number(taskPriority);

    if (!name) {
      setTaskError("Enter a task name.");
      return;
    }

    if (
      !Number.isSafeInteger(minutes) ||
      minutes < 1
    ) {
      setTaskError(
        "Study time must equal at least one minute.",
      );
      return;
    }

    if (
      !taskDeadline ||
      !Number.isFinite(
        new Date(taskDeadline).getTime(),
      )
    ) {
      setTaskError("Enter a valid deadline.");
      return;
    }

    if (
      new Date(taskDeadline).getTime() <= Date.now()
    ) {
      setTaskError("Deadline must be in the future.");
      return;
    }

    if (![1, 2, 3].includes(priority)) {
      setTaskError("Select a priority.");
      return;
    }

    const task = {
      id: editingTaskId ?? crypto.randomUUID(),
      name,
      course: taskCourse.trim() || null,
      deadline: `${taskDeadline}:00`,
      estimated_minutes: minutes,
      priority,
    };

    setTasks((current) =>
      editingTaskId
        ? current.map((item) =>
            item.id === editingTaskId ? task : item,
          )
        : [...current, task],
    );

    resetTaskForm();
    setPlannerError("");

    clearSchedule();
  }

  function addAvailability(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault();

    if (
      !availabilityStartDate ||
      !availabilityEndDate ||
      !availabilityStart ||
      !availabilityEnd
    ) {
      setAvailabilityError(
        "Enter a start and end date and time.",
      );
      return;
    }

    const startDateTime = new Date(
      `${availabilityStartDate}T${availabilityStart}`,
    ).getTime();

    const endDateTime = new Date(
      `${availabilityEndDate}T${availabilityEnd}`,
    ).getTime();

    if (
      !Number.isFinite(startDateTime) ||
      !Number.isFinite(endDateTime)
    ) {
      setAvailabilityError(
        "Enter valid dates and times.",
      );
      return;
    }

    if (startDateTime <= Date.now()) {
      setAvailabilityError(
        "Availability must start in the future.",
      );
      return;
    }

    if (endDateTime <= startDateTime) {
      setAvailabilityError(
        "End time must be after the start time.",
      );
      return;
    }

    const start = toApiDateTime(
      availabilityStartDate,
      availabilityStart,
    );

    const end = toApiDateTime(
      availabilityEndDate,
      availabilityEnd,
    );

    const overlaps = availability.some(
      (window) =>
        window.id !== editingAvailabilityId &&
        start < window.end &&
        end > window.start,
    );

    if (overlaps) {
      setAvailabilityError(
        "This window overlaps another availability window.",
      );
      return;
    }

    const window = {
      id:
        editingAvailabilityId ??
        crypto.randomUUID(),
      start,
      end,
    };

    setAvailability((current) =>
      editingAvailabilityId
        ? current.map((item) =>
            item.id === editingAvailabilityId
              ? window
              : item,
          )
        : [...current, window],
    );

    setEditingAvailabilityId(null);
    setAvailabilityStartDate("");
    setAvailabilityEndDate("");
    setAvailabilityStart("09:00");
    setAvailabilityEnd("11:00");
    setAvailabilityError("");
    setPlannerError("");

    clearSchedule();
  }

  function editAvailability(
    window: AvailabilityBlock,
  ) {
    setEditingAvailabilityId(window.id);

    setAvailabilityStartDate(
      window.start.slice(0, 10),
    );
    setAvailabilityEndDate(window.end.slice(0, 10));
    setAvailabilityStart(window.start.slice(11, 16));
    setAvailabilityEnd(window.end.slice(11, 16));

    setAvailabilityError("");
    clearSchedule();
  }

  function cancelAvailabilityEdit() {
    setEditingAvailabilityId(null);
    setAvailabilityStartDate("");
    setAvailabilityEndDate("");
    setAvailabilityStart("09:00");
    setAvailabilityEnd("11:00");
    setAvailabilityError("");
  }

  async function submitPlanner(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault();

    if (!tasks.length || !availability.length) {
      setPlannerError(
        "Add at least one task and one availability window.",
      );
      return;
    }

    const sessionLength = sessionMinutes
      ? Number(sessionMinutes)
      : null;

    const minimumBreak = Number(minBreakMinutes);

    if (
      sessionLength !== null &&
      (!Number.isSafeInteger(sessionLength) ||
        sessionLength < 1)
    ) {
      setPlannerError(
        "Session length must be a whole number greater than zero.",
      );
      return;
    }

    if (
      !Number.isSafeInteger(minimumBreak) ||
      minimumBreak < 0
    ) {
      setPlannerError(
        "Minimum break must be zero or more minutes.",
      );
      return;
    }

    const input: PlannerInput = {
      tasks: tasks.map(
        ({
          id,
          name,
          course,
          deadline,
          estimated_minutes,
          priority,
        }) => ({
          id,
          name,
          course,
          deadline,
          estimated_minutes,
          priority,
        }),
      ),

      availability: availability.map(
        ({ start, end }) => ({
          start,
          end,
        }),
      ),

      preferences: {
        study_period: studyPeriod,
        session_minutes: sessionLength,
        min_break_minutes: minimumBreak,
        spread_across_days: spreadAcrossDays,
      },
    };

    setPlannerError("");
    setPlanningMessage("");
    setPlanningState("loading");
    setIsGenerating(true);
    setSchedule(null);
    setScheduledTasks(input.tasks);

    try {
      const response = await fetch("/api/plan", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(input),
      });

      let body: unknown;

      try {
        body = await response.json();
      } catch {
        throw new Error(
          "The planning API returned an invalid response.",
        );
      }

      if (!isPlannerApiResponse(body)) {
        throw new Error(
          "The planning API returned an unexpected response.",
        );
      }

      if (body.status === "infeasible") {
        setPlanningState("infeasible");

        setPlanningMessage(
          "Not enough available time to complete all tasks before their deadlines.",
        );

        setScheduledTasks([]);
        return;
      }

      if (body.status === "error") {
        throw new Error(body.message);
      }

      if (!response.ok) {
        throw new Error(
          `The planning API returned HTTP ${response.status}.`,
        );
      }

      const taskIds = new Set(
        input.tasks.map((task) => task.id),
      );

      if (
        body.schedule.blocks.some(
          (block) => !taskIds.has(block.task_id),
        )
      ) {
        throw new Error(
          "The planning API returned a session for an unknown task.",
        );
      }

      setSchedule(body.schedule);

      setPlanningState(
        body.schedule.blocks.length
          ? "success"
          : "empty",
      );

      setPlanningMessage(
        body.schedule.blocks.length
          ? ""
          : "No study sessions were generated.",
      );
    } catch (error) {
      setPlanningState("error");

      setPlanningMessage(
        error instanceof TypeError
          ? "Unable to connect to the planning API. Check that the backend is running."
          : error instanceof Error
            ? error.message
            : "Unable to generate a schedule.",
      );
    } finally {
      setIsGenerating(false);
    }
  }

  const plannedMinutes = tasks.reduce(
    (total, task) =>
      total + task.estimated_minutes,
    0,
  );

  return (
    <div className="planner-app">
      <header className="planner-header">
        <div className="brand">
          <span className="brand-name">
            Study Planner
          </span>
        </div>
      </header>

      <main className="planner-main">
        <section
          aria-labelledby="welcome-title"
          className="planner-hero"
        >
          <h1 id="welcome-title">Study Planner</h1>

          <p className="planner-intro">
            Add your tasks and availability, then
            generate a study schedule.
          </p>
        </section>

        <fieldset
          aria-label="Planner input"
          className="planner-layout planner-fieldset"
          disabled={isGenerating}
        >
          <section
            aria-labelledby="builder-title"
            className="planner-card builder-card"
          >
            <header className="planner-card-heading">
              <h2 id="builder-title">
                Plan Details
              </h2>
            </header>

            {/* Tasks */}

            <form
              className="planner-form-section"
              onSubmit={addTask}
            >
              <div className="planner-section-heading">
                <h3>Tasks</h3>
              </div>

              <label className="planner-field">
                <span>Task name</span>

                <input
                  autoComplete="off"
                  className="planner-input"
                  onChange={(event) => {
                    setTaskName(event.target.value);
                    setTaskError("");
                  }}
                  placeholder="Review biology lecture notes"
                  required
                  value={taskName}
                />
              </label>

              <div className="task-details-grid">
                <label className="planner-field">
                  <span>
                    Course{" "}
                    <span className="field-optional">
                      (optional)
                    </span>
                  </span>

                  <input
                    className="planner-input"
                    onChange={(event) => {
                      setTaskCourse(
                        event.target.value,
                      );
                      setTaskError("");
                    }}
                    placeholder="BIOL 005"
                    value={taskCourse}
                  />
                </label>

                <label className="planner-field">
                  <span>Deadline</span>

                  <input
                    className="planner-input"
                    onChange={(event) => {
                      setTaskDeadline(
                        event.target.value,
                      );
                      setTaskError("");
                    }}
                    required
                    type="datetime-local"
                    value={taskDeadline}
                  />
                </label>

                <label className="planner-field">
                  <span>
                    Estimated study time
                  </span>

                  <div className="planner-input-wrap">
                    <input
                      className="planner-input with-unit-select"
                      min={taskTimeUnit === "hours" ? "0.01" : "1"}
                      onChange={(event) => {
                        setTaskStudyTime(
                          event.target.value,
                        );
                        setTaskError("");
                      }}
                      required
                      step={taskTimeUnit === "hours" ? "any" : "1"}
                      type="number"
                      value={taskStudyTime}
                    />

                    <select
                      aria-label="Study time unit"
                      className="input-suffix input-unit-select"
                      onChange={(event) => {
                        const value = event.target.value;
                        if (value === "minutes" || value === "hours") {
                          const currentMinutes = Math.round(
                            Number(taskStudyTime) *
                              (taskTimeUnit === "hours" ? 60 : 1),
                          );
                          setTaskStudyTime(
                            formatStudyTime(currentMinutes, value),
                          );
                          setTaskTimeUnit(value);
                          setTaskError("");
                        }
                      }}
                      value={taskTimeUnit}
                    >
                      <option value="minutes">minutes</option>
                      <option value="hours">hours</option>
                    </select>
                  </div>
                </label>

                <label className="planner-field">
                  <span>Priority</span>

                  <select
                    className="planner-input"
                    onChange={(event) => {
                      setTaskPriority(
                        event.target.value,
                      );
                      setTaskError("");
                    }}
                    required
                    value={taskPriority}
                  >
                    <option value="">
                      Select priority
                    </option>

                    <option value="1">Low</option>
                    <option value="2">Medium</option>
                    <option value="3">High</option>
                  </select>
                </label>
              </div>

              <div className="task-submit-row">
                {taskError && (
                  <p
                    className="planner-error"
                    role="alert"
                  >
                    {taskError}
                  </p>
                )}

                <button
                  className="planner-button"
                  type="submit"
                >
                  {editingTaskId ? "Save Task" : "Add Task"}
                </button>
              </div>

              {editingTaskId && (
                <button
                  className="cancel-edit-button"
                  onClick={resetTaskForm}
                  type="button"
                >
                  Cancel editing
                </button>
              )}
            </form>

            {/* Availability */}

            <form
              className="planner-form-section availability-form"
              onSubmit={addAvailability}
            >
              <div className="planner-section-heading">
                <h3>Availability</h3>
              </div>

              <div className="planner-form-row availability-date-row">
                <label className="planner-field">
                  <span>Start date</span>

                  <input
                    className="planner-input"
                    onChange={(event) => {
                      const date = event.target.value;
                      setAvailabilityStartDate(date);
                      if (
                        !availabilityEndDate ||
                        availabilityEndDate < date
                      ) {
                        setAvailabilityEndDate(date);
                      }
                      setAvailabilityError("");
                    }}
                    required
                    type="date"
                    max={availabilityEndDate || undefined}
                    value={availabilityStartDate}
                  />
                </label>

                <label className="planner-field">
                  <span>End date</span>

                  <input
                    className="planner-input"
                    onChange={(event) => {
                      setAvailabilityEndDate(
                        event.target.value,
                      );
                      setAvailabilityError("");
                    }}
                    required
                    type="date"
                    min={availabilityStartDate || undefined}
                    value={availabilityEndDate}
                  />
                </label>
              </div>

              <div className="planner-form-row time-row">
                <label className="planner-field">
                  <span>Start time</span>

                  <input
                    className="planner-input"
                    onChange={(event) => {
                      setAvailabilityStart(
                        event.target.value,
                      );
                      setAvailabilityError("");
                    }}
                    required
                    type="time"
                    value={availabilityStart}
                  />
                </label>

                <label className="planner-field">
                  <span>End time</span>

                  <input
                    className="planner-input"
                    onChange={(event) => {
                      setAvailabilityEnd(
                        event.target.value,
                      );
                      setAvailabilityError("");
                    }}
                    required
                    type="time"
                    value={availabilityEnd}
                  />
                </label>

                <button
                  className="planner-button"
                  type="submit"
                >
                  {editingAvailabilityId
                    ? "Save Window"
                    : "Add Window"}
                </button>
              </div>

              {availabilityError && (
                <p
                  className="planner-error"
                  role="alert"
                >
                  {availabilityError}
                </p>
              )}

              {editingAvailabilityId && (
                <button
                  className="cancel-edit-button"
                  onClick={
                    cancelAvailabilityEdit
                  }
                  type="button"
                >
                  Cancel editing
                </button>
              )}
            </form>

            {/* Preferences */}

            <section
              aria-labelledby="preferences-title"
              className="planner-form-section"
            >
              <div className="planner-section-heading">
                <h3 id="preferences-title">
                  Preferences
                </h3>
              </div>

              <div className="task-details-grid">
                <label className="planner-field">
                  <span>Preferred study time</span>

                  <select
                    className="planner-input"
                    onChange={(event) => {
                      const value =
                        event.target.value;

                      if (
                        value === "morning" ||
                        value === "afternoon" ||
                        value === "evening" ||
                        value === "any"
                      ) {
                        setStudyPeriod(value);
                      }

                      clearSchedule();
                    }}
                    value={studyPeriod}
                  >
                    <option value="any">
                      Any time
                    </option>

                    <option value="morning">
                      Morning
                    </option>

                    <option value="afternoon">
                      Afternoon
                    </option>

                    <option value="evening">
                      Evening
                    </option>
                  </select>
                </label>

                <label className="planner-field">
                  <span>
                    Preferred session length{" "}
                    <span className="field-optional">
                      (optional)
                    </span>
                  </span>

                  <div className="planner-input-wrap">
                    <input
                      className="planner-input"
                      min="1"
                      onChange={(event) => {
                        setSessionMinutes(
                          event.target.value,
                        );
                        clearSchedule();
                      }}
                      step="1"
                      type="number"
                      value={sessionMinutes}
                    />

                    <span className="input-suffix">
                      minutes
                    </span>
                  </div>
                </label>

                <label className="planner-field">
                  <span>Minimum break</span>

                  <div className="planner-input-wrap">
                    <input
                      className="planner-input"
                      min="0"
                      onChange={(event) => {
                        setMinBreakMinutes(
                          event.target.value,
                        );
                        clearSchedule();
                      }}
                      required
                      step="1"
                      type="number"
                      value={minBreakMinutes}
                    />

                    <span className="input-suffix">
                      minutes
                    </span>
                  </div>
                </label>

                <label className="preference-toggle">
                  <input
                    checked={spreadAcrossDays}
                    onChange={(event) => {
                      setSpreadAcrossDays(
                        event.target.checked,
                      );
                      clearSchedule();
                    }}
                    type="checkbox"
                  />

                  <span>
                    Spread sessions across days
                  </span>
                </label>
              </div>
            </section>
          </section>

          {/* Current input preview */}

          <section
            aria-labelledby="preview-title"
            className="planner-card preview-card"
          >
            <header className="planner-card-heading preview-heading">
              <h2 id="preview-title">
                Current Plan
              </h2>
            </header>

            <div className="plan-summary">
              <div>
                <strong>{tasks.length}</strong>
                <span>
                  {tasks.length === 1
                    ? "task"
                    : "tasks"}
                </span>
              </div>

              <span className="summary-divider" />

              <div>
                <strong>
                  {availability.length}
                </strong>

                <span>
                  {availability.length === 1
                    ? "time window"
                    : "time windows"}
                </span>
              </div>

              {plannedMinutes > 0 && (
                <span className="summary-total">
                  {formatDuration(plannedMinutes)}{" "}
                  total
                </span>
              )}
            </div>

            <section className="preview-section">
              <header className="preview-section-heading">
                <h3>Tasks</h3>
                <span>{tasks.length}</span>
              </header>

              {tasks.length ? (
                <ul className="preview-list">
                  {tasks.map((task) => (
                    <li
                      className="preview-item"
                      key={task.id}
                    >
                      <span className="preview-item-title">
                        <strong>{task.name}</strong>

                        <small>
                          {task.course ||
                            "No course"}
                          {" · "}
                          {task.priority === 3
                            ? "High"
                            : task.priority === 2
                              ? "Medium"
                              : "Low"}
                          {" priority · Due "}
                          {formatDateTime(
                            task.deadline,
                          )}
                        </small>
                      </span>

                      <span className="preview-item-detail">
                        {formatDuration(
                          task.estimated_minutes,
                        )}
                      </span>

                      <span className="preview-item-actions">
                        <button
                          aria-label={`Edit ${task.name}`}
                          className="remove-item"
                          onClick={() => editTask(task)}
                          type="button"
                        >
                          Edit
                        </button>

                        <button
                          aria-label={`Remove ${task.name}`}
                          className="remove-item"
                          onClick={() => {
                            setTasks((current) =>
                              current.filter(
                                (item) => item.id !== task.id,
                              ),
                            );

                            if (editingTaskId === task.id) {
                              resetTaskForm();
                            }

                            clearSchedule();
                          }}
                          type="button"
                        >
                          Remove
                        </button>
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="preview-empty">
                  No tasks added.
                </p>
              )}
            </section>

            <section className="preview-section">
              <header className="preview-section-heading">
                <h3>Availability</h3>
                <span>
                  {availability.length}
                </span>
              </header>

              {availability.length ? (
                <ul className="preview-list">
                  {availability.map(
                    (window) => (
                      <li
                        className="preview-item availability-item"
                        key={window.id}
                      >
                        <span className="preview-item-title">
                          <strong>
                            {formatAvailabilityDates(
                              window.start,
                              window.end,
                            )}
                          </strong>

                          <small>
                            {formatTime(
                              window.start.slice(
                                11,
                                16,
                              ),
                            )}
                            {" – "}
                            {formatTime(
                              window.end.slice(
                                11,
                                16,
                              ),
                            )}
                          </small>
                        </span>

                        <button
                          aria-label={`Edit availability ${formatAvailabilityDates(
                            window.start,
                            window.end,
                          )}`}
                          className="remove-item"
                          onClick={() =>
                            editAvailability(
                              window,
                            )
                          }
                          type="button"
                        >
                          Edit
                        </button>

                        <button
                          aria-label={`Remove availability ${formatAvailabilityDates(
                            window.start,
                            window.end,
                          )}`}
                          className="remove-item"
                          onClick={() => {
                            setAvailability(
                              (current) =>
                                current.filter(
                                  (item) =>
                                    item.id !==
                                    window.id,
                                ),
                            );

                            if (
                              editingAvailabilityId ===
                              window.id
                            ) {
                              cancelAvailabilityEdit();
                            }

                            clearSchedule();
                          }}
                          type="button"
                        >
                          Remove
                        </button>
                      </li>
                    ),
                  )}
                </ul>
              ) : (
                <p className="preview-empty">
                  No availability added.
                </p>
              )}
            </section>
          </section>
        </fieldset>

        <form
          className="planner-submit-section"
          onSubmit={submitPlanner}
        >
          {plannerError && (
            <p
              className="planner-error"
              role="alert"
            >
              {plannerError}
            </p>
          )}

          <button
            className="planner-button planner-submit-button"
            disabled={isGenerating}
            type="submit"
          >
            {isGenerating
              ? "Generating..."
              : "Generate Schedule"}
          </button>
        </form>

        <ScheduleOutput
          availability={availability}
          message={planningMessage}
          schedule={schedule}
          state={planningState}
          tasks={scheduledTasks}
        />
      </main>
    </div>
  );
}