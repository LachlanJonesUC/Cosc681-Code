from dataclasses import dataclass

@dataclass(frozen=True)
class SrSsLabel:
    NEVER: str = '1_Never Smoked'
    EX: str = '2_Ex Smoker'
    CURRENT: str = '3_Current Smoker'