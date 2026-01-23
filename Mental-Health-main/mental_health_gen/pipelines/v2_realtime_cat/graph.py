# mental_health_gen/pipelines/v2_realtime_cat/graph.py
from langgraph.graph import END, StateGraph

from .nodes.calibration_node import calibration_node
from .nodes.calibration_node_bypass import calibration_node as calibration_node_bypass
from .nodes.evaluation_node import evaluation_node
from .nodes.generation_node import generation_node
from .nodes.stopping_node import stopping_node
from .state import CATState


def build_graph():
    g = StateGraph(CATState)

    g.add_node("generation", generation_node)
    g.add_node("calibration", calibration_node)
    g.add_node("calibration_bypass", calibration_node_bypass)
    g.add_node("evaluation", evaluation_node)
    g.add_node("stopping", stopping_node)

    g.set_entry_point("generation")
    g.add_edge("generation", "calibration")
    g.add_edge("calibration", "evaluation")
    g.add_edge("evaluation", "stopping")

    def route(state: CATState):
        return END if state.get("done", False) else "generation"

    g.add_conditional_edges("stopping", route)
    return g.compile()
