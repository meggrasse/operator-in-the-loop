import datetime as dt
from enum import Enum

FIELDLAB_ROOT_NODE_NAME = "fieldlab"

# TODO: update to StrEnum i think
class SensorDataKind(Enum):
    PRESSURE = 1
    FLOW = 2

    @property
    def label(self) -> str:
        match self:
            case SensorDataKind.PRESSURE:
                return "Pressure"
            case SensorDataKind.FLOW:
                return "Flow"

    @property
    def unit(self) -> str:
        match self:
            case SensorDataKind.PRESSURE:
                return "m"
            case SensorDataKind.FLOW:
                return "L/s"

    def to_str(self):
        match self:
            case SensorDataKind.PRESSURE:
                return "pressure"
            case SensorDataKind.FLOW:
                return "flow"

# TODO: update to StrEnum i think
class DeviceKind(Enum):
    CLAVAL = 1
    INFLOWSENSE_1P = 2
    INFRASENSE_TSRT = 3
    TECHNOLOG = 4

    @classmethod
    def from_str(cls, raw: str):
        match raw:
            case "Cla-Val" | "claval_prv":
                return cls.CLAVAL
            case "InflowSense" | "Inflowmatix":
                return cls.INFLOWSENSE_1P
            # TODO: treating inflowmatix as the same for now
            case "InfraSense RT" | "infrasense_tsrt":
                return cls.INFRASENSE_TSRT
            case "flow_logger":
                return cls.TECHNOLOG
            case _:
                raise ValueError("Unmatched raw str: %s", raw)

    # TODO: update to StrEnum
    def to_str(self) -> str:
        match self:
            case DeviceKind.CLAVAL:
                return "claval"
            case DeviceKind.INFLOWSENSE_1P:
                return "inflowsense_1p"
            case DeviceKind.INFRASENSE_TSRT:
                return "infrasense_tsrt"
            case DeviceKind.TECHNOLOG:
                return "technolog"
    
    def sensor_nodetype(self, data_kind: SensorDataKind) -> str:
        if self is DeviceKind.TECHNOLOG:
            return data_kind.to_str()
        else:
            return self.to_str()

class ValveTerminalOption(Enum):
    NONE = 0
    INLET = 1
    OUTLET = 2

    def to_str(self) -> str:
        match self:
            case ValveTerminalOption.NONE:
                raise ValueError("Value does not implement current function.")
            case ValveTerminalOption.INLET:
                return "Inlet"
            case ValveTerminalOption.OUTLET:
                return "Outlet"
            
class LinkRelationship(Enum):
    ANCESTOR = 1
    DESCENDENT = 2
    PARENT = 3
    CHILD = 4

    def operator(self) -> str:
        match self:
            case LinkRelationship.ANCESTOR:
                return "<<"
            case LinkRelationship.DESCENDENT:
                return ">>"
            case LinkRelationship.PARENT:
                return "<-"
            case LinkRelationship.CHILD:
                return "->"
            case _:
                raise ValueError(f"Unexpected LinkRelationship: {self}")
    
    def to_str(self) -> str:
        match self:
            case LinkRelationship.ANCESTOR:
                return "ancestor"
            case LinkRelationship.DESCENDENT:
                return "descendent"
            case _:
                raise ValueError(f"Unexpected LinkRelationship: {self}")

class TimedAttributeReadError(Exception):
    """
    An exception was raised by InfraDB2 whilst attempting to read attributes
    via timed links. No data was returned.
    """

    def __init__(self, message, from_name: str, from_nodeuuid: str, to_nodetype: str):
        self.from_name = from_name
        self.from_nodeuuid = from_nodeuuid
        self.to_nodetype = to_nodetype
        super().__init__(message)

    def __str__(self):
        return f"{self.args[0]} [from_name=\"{self.from_name}\" from_nodeuuid=\"{self.from_nodeuuid}\" to_nodetype=\"{self.to_nodetype}\"]"


class TimedAttributeRangeError(Exception):
    """
    InfraDB2 successfully read the specified attributes, but none of the
    returned timed links contain the relevant time range.
    """

    def __init__(
        self,
        message,
        from_name: str,
        from_nodeuuid: str,
        to_nodetype: str,
        start_date: dt.date,
        end_date: dt.date
    ):
        self.from_name = from_name
        self.from_nodeuuid = from_nodeuuid
        self.to_nodetype = to_nodetype
        self.start_date = start_date
        self.end_date = end_date
        super().__init__(message)

    def __str__(self):
        return f"{self.args[0]} [from_name=\"{self.from_name}\" from_nodeuuid=\"{self.from_nodeuuid}\" to_nodetype=\"{self.to_nodetype}\" start_date=\"{self.start_date}\" end_date=\"{self.end_date}\"]"

class NotInFieldLabError(Exception):
    """
    Site belongs to a DMA that isn't in the field lab, despite being a
    descendent of the field lab node.
    """

    def __init__(self, message, name: str, nodeuuid: str):
        self.name = name
        self.nodeuuid = nodeuuid
        super().__init__(message)

    def __str__(self):
        return f"{self.args[0]} [name=\"{self.name}\" nodeuuid=\"{self.nodeuuid}\"]"


class NoSensorDataForTimeHorizon(Exception):
    """
    No sensor data is available for the reported time horizon.
    """

    def __init__(
        self,
        message,
        data_kind: SensorDataKind,
        site_name: str,
        device_nodeuuid: str,
        device_kind: DeviceKind,
        start_date: dt.date,
        end_date: dt.date,
    ):
        self.data_kind = data_kind
        self.site_name = site_name
        self.device_nodeuuid = device_nodeuuid
        self.device_kind = device_kind
        self.start_date = start_date
        self.end_date = end_date
        super().__init__(message)

    def __str__(self):
        return f"{self.args[0]} [data_kind=\"{self.data_kind}\" site_name=\"{self.site_name}\" device_nodeuuid=\"{self.device_nodeuuid}\" device_kind=\"{self.device_kind.to_str()}\" start_date=\"{self.start_date}\" end_date=\"{self.end_date}\"]"