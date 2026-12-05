"""RiskManager full (DPS + Kelly + metals 10%)."""
import base64
from app.agents._rm_0 import DATA as _D0
from app.agents._rm_1 import DATA as _D1
from app.agents._rm_2 import DATA as _D2
from app.agents._rm_3 import DATA as _D3
_src = base64.b64decode(_D0 + _D1 + _D2 + _D3).decode()
_ns = {"__name__": __name__}
exec(_src, _ns)
RiskManager = _ns["RiskManager"]
__all__ = ["RiskManager"]
