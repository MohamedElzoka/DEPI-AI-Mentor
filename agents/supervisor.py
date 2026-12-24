"""
Supervisor Agent and LangGraph workflow definition.

The Supervisor orchestrates all specialized agents by reading the `next_agent`
field in the shared state and routing execution accordingly.

Turn model
----------
One call to `mentor_graph.invoke(state)` is one chat turn. The graph starts at
the `supervisor` node, which resets the per-turn bookkeeping, and then routes to
the agent named in `next_agent`. Every agent node returns to the supervisor.

A turn ends (routes to END) when:

* an agent sets ``turn_complete`` — it produced a reply and needs the student
  to answer before anything else happens (assessment questions, interview
  questions, a pending assignment submission);
* an agent asks for its own turn again (``next_agent`` == the agent that just
  ran) — same situation, expressed by the older agents;
* ``next_agent`` is ``complete``, missing or unknown;
* the turn has already run ``MAX_STEPS_PER_TURN`` agents, so a misconfigured
  stage can never spin the graph until LangGraph raises GraphRecursionError.

Routing a node back to itself used to loop forever (evaluation with no
submission, assessment between questions, interview between questions), which
is what produced the GraphRecursionError on the first chat message.
"""

from typing import Callable, Dict

from langgraph.graph import END, StateGraph

from agents.adaptive import AdaptiveLearningAgent
from agents.assessment import AssessmentAgent
from agents.assignment import AssignmentAgent
from agents.career import CareerAdvisorAgent
from agents.content import ContentAgent
from agents.evaluation import EvaluationAgent
from agents.interview import InterviewAgent
from agents.learning_path import LearningPathAgent
from state import AgentState


# ---------------------------------------------------------------------------
# Agent singletons
# ---------------------------------------------------------------------------

AGENTS: Dict[str, object] = {
    "assessment": AssessmentAgent(),
    "learning_path": LearningPathAgent(),
    "content": ContentAgent(),
    "assignment": AssignmentAgent(),
    "evaluation": EvaluationAgent(),
    "adaptive": AdaptiveLearningAgent(),
    "interview": InterviewAgent(),
    "career": CareerAdvisorAgent(),
}

NODE_NAMES = tuple(AGENTS.keys())

# Hard ceiling on how many agents one chat turn may run. A normal turn runs one
# agent; a chain (assessment finished -> learning path -> content -> assignment)
# runs a few. Anything beyond this is a routing mistake, not a real workflow.
MAX_STEPS_PER_TURN = 8


# ---------------------------------------------------------------------------
# Node wrappers — each node calls its agent's run() method
# ---------------------------------------------------------------------------

def make_node(name: str, agent) -> Callable[[AgentState], AgentState]:
    """Wrap an agent as a graph node, recording who ran and how many ran."""

    def node(state: AgentState) -> AgentState:
        state["last_agent"] = name
        state["step_count"] = int(state.get("step_count") or 0) + 1
        return agent.run(state)

    node.__name__ = f"run_{name}"
    return node


def supervisor(state: AgentState) -> AgentState:
    """Dispatch node. It only exists so the router has a single entry point."""
    return state


# ---------------------------------------------------------------------------
# Router function — reads next_agent from state to determine next node
# ---------------------------------------------------------------------------

def route(state: AgentState) -> str:
    """
    Routing function used as the conditional edge after the supervisor.
    Maps the `next_agent` string to the corresponding graph node name, or END
    when this turn is over.
    """
    if state.get("turn_complete"):
        return END

    target = state.get("next_agent")
    if not target or target in ("complete", "await_user"):
        return END

    if target not in NODE_NAMES:
        return END

    # The agent that just ran wants to run again: that is a reply the student
    # has to answer, so hand control back instead of looping.
    if target == state.get("last_agent"):
        return END

    if int(state.get("step_count") or 0) >= MAX_STEPS_PER_TURN:
        return END

    return target


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """
    Build and return the compiled LangGraph StateGraph for the full
    DEPI AI Mentor multi-agent workflow.
    """
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor)

    for name, agent in AGENTS.items():
        graph.add_node(name, make_node(name, agent))

    # Every turn starts at the supervisor, which routes on `next_agent`.
    graph.set_entry_point("supervisor")
    graph.add_conditional_edges("supervisor", route)

    # Every agent hands control back to the supervisor.
    for name in NODE_NAMES:
        graph.add_edge(name, "supervisor")

    return graph.compile()


# Compile the graph once at module import time
mentor_graph = build_graph()


# ---------------------------------------------------------------------------
# Turn entry point
# ---------------------------------------------------------------------------

def prepare_turn(state: AgentState) -> AgentState:
    """
    Clear the per-turn bookkeeping before a new chat turn.

    The state travels through the client (and through the database), so a
    `turn_complete` flag or a spent step budget from the previous turn would
    otherwise leak into this one and end it before any agent ran.
    """
    prepared: AgentState = dict(state)  # type: ignore[assignment]
    prepared["last_agent"] = None
    prepared["turn_complete"] = False
    prepared["step_count"] = 0
    return prepared


def run_turn(state: AgentState, recursion_limit: int = 40) -> AgentState:
    """Run exactly one chat turn through the graph."""
    return mentor_graph.invoke(prepare_turn(state), {"recursion_limit": recursion_limit})
