# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

from metamotivo.agents.crl.agent import CRLAgentConfig
from metamotivo.agents.fb.agent import FBAgentConfig
from metamotivo.agents.fb.flow_bc.agent import FBFlowBCAgentConfig
from metamotivo.agents.fb_pi_switch.agent import FBPiSwitchAgentConfig
from metamotivo.agents.gas.agent import GASAgentConfig
from metamotivo.agents.hilp.agent import HilpAgentConfig
from metamotivo.agents.hilp.flow_bc.agent import HilpFlowBCAgentConfig
from metamotivo.agents.mqe.agent import MQEAgentConfig
from metamotivo.agents.td_jepa.agent import TDJEPAAgentConfig
from metamotivo.agents.td_jepa.flow_bc.agent import TDJEPAFlowBCAgentConfig

Agent = (
    GASAgentConfig
    | TDJEPAAgentConfig
    | TDJEPAFlowBCAgentConfig
    | FBAgentConfig
    | FBFlowBCAgentConfig
    | HilpAgentConfig
    | HilpFlowBCAgentConfig
    | CRLAgentConfig
    | MQEAgentConfig
    | FBPiSwitchAgentConfig
)
