import ast
import datetime as dt
import logging
from pathlib import Path
from typing import Dict, List, Optional
import warnings

import infradb2
from infradb2 import InfraDB2
import numpy as np
import pandas as pd

from .infradb2_types import *


warnings.simplefilter(action="ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FLOW_SITE_NAME_BWFL_ID_MAP = {
    "Stoke Lane PRV": "StokeLnPRV",
    "Woodland Way PRV": "WoodlandWayPRV",
    "Lodge Causeway PRV": "LodgeCausewayPRV",
    "Snowdon Road DBV": "SnowdenRdDBV",
    "New Station Way DBV": "NewStationWayDBV",
    "Coldharbour Lane PRV": "wastemeter_2297"
}
PRESSURE_SITE_NAME_BWFL_ID_MAP = {
    "CVLOG35 Wren Drive": "CVLOG35_Wren_Drive_FH",
    "BWFL 22 (CP)": "BWFL 22 (CP)",
    "Little Hayes (Leak 8) Post Leak": "Little Hayes (LEAK 8) Post Leak",
    "Little Hayes (Leak 8)": "Little Hayes (LEAK 8)",
}
PRESSURE_PRV_SITE_NAME_BWFL_ID_INLET_MAP = {
    "Stoke Lane PRV": "StokeLnPRV_inlet",
    "Snowdon Road DBV": "SnowdonRdPRV_inlet",
    "Woodland Way PRV": "WoodlandPRV_inlet",
    "New Station Way DBV": "New Station Way PRV inlet",
    "Lodge Causeway PRV": "Lodge Causeway PRV inlet_M",
    "Coldharbour Lane PRV": "Coldharbour Lane PRV inlet",
}
PRESSURE_PRV_SITE_NAME_BWFL_ID_OUTLET_MAP = {
    "Stoke Lane PRV": "StokeLnPRV_outlet",
    "Snowdon Road DBV": "SnowdonRdPRV_outlet",
    "Woodland Way PRV": "WoodlandPRV_outlet",
    "New Station Way DBV": "New Station Way PRV outlet",
    "Lodge Causeway PRV": "Lodge Causeway PRV outlet_M",
    "Coldharbour Lane PRV": "Coldharbour Lane PRV outlet",
}

HARDCODED_GROUND_OFFSET_MAP = {
    "BWFL_A09": -0.2,
    "BWFL 14": -0.3,
    "BWFL 43": -0.15,
    "BWFL 19": -0.4,
}


def fetch_sensor_data(
    data_kind: SensorDataKind,
    device_table: pd.DataFrame,
    start_date: dt.date,
    end_date: dt.date,
) -> pd.DataFrame:
    """
    Fetches field lab (i.e. BWFL) data from InfraDB2. Assumes a time horizon of
    24 hrs and resolution  of 15 min.

    :param: data_kind: The kind of data to fetch.

    :return: Dataframe of fetched data, indexed by timestamps. `NA` indicates
    no sensor data is available for a given device.
    """

    db = infradb2.InfraDB2("infradb2")
    db.login()

    def data_column(
        site_name: str,
        device_kind: DeviceKind,
        valve_terminal: ValveTerminalOption,
    ) -> str:
        """
        Returns the data column to read from in InfraDB2 per the passed
        context.
        """
        match data_kind:
            case SensorDataKind.PRESSURE:
                match device_kind:
                    case DeviceKind.CLAVAL:
                        if (
                            site_name.startswith("CVLOG35")
                            or valve_terminal == ValveTerminalOption.INLET
                        ):
                            return "pressure_in"
                        else:
                            raise ValueError()
                    case DeviceKind.INFRASENSE_TSRT:
                        match valve_terminal:
                            case ValveTerminalOption.INLET:
                                return "pressure_in"
                            case ValveTerminalOption.OUTLET:
                                return "pressure_out"
                            case ValveTerminalOption.NONE:
                                raise ValueError(
                                    f"{device_kind.to_str()} only supported for PRVs."
                                )
                    case DeviceKind.INFLOWSENSE_1P | DeviceKind.TECHNOLOG:
                        return "pressure"
                    case _:
                        raise ValueError(f"Unexpected device_kind: {device_kind}")
            case SensorDataKind.FLOW:
                match device_kind:
                    case (
                        DeviceKind.CLAVAL
                        | DeviceKind.INFRASENSE_TSRT
                        | DeviceKind.TECHNOLOG
                    ):
                        return "flow"
                    case _:
                        raise ValueError(f"Unexpected nodetype: {device_kind}")
            case _:
                raise ValueError(f"Unexpected data_kind: {data_kind}")

    def read_timed_links(
        from_name: str,
        from_nodeuuid: str,
        to_nodetype: str,
        relationship: LinkRelationship,
        attributes: List[str],
        valve_terminal: ValveTerminalOption,
    ) -> pd.Series:
        try:
            if valve_terminal is ValveTerminalOption.NONE:
                timed_attributes = db.frame(
                    f"read attribute {", ".join(attributes)} from {from_nodeuuid}{relationship.operator()}{to_nodetype}"
                )
            else:
                timed_attributes = db.frame(
                    f'read attribute {", ".join(attributes)} from {from_nodeuuid}{relationship.operator()}"{valve_terminal.to_str()}"{relationship.operator()}{to_nodetype}'
                )
        except:
            raise TimedAttributeReadError(
                "Timed attribute query failed.",
                from_name=from_name,
                from_nodeuuid=from_nodeuuid,
                to_nodetype=to_nodetype,
            )

        for i in timed_attributes.index:
            valid_from = pd.Timestamp(timed_attributes.at[i, "#valid_from"], tz="UTC")
            valid_to = pd.Timestamp(timed_attributes.at[i, "#valid_to"], tz="UTC")
            start_date_within_range = pd.isna(valid_from) or valid_from <= pd.Timestamp(
                start_date, tz="UTC"
            )
            end_date_within_range = pd.isna(valid_to) or valid_to > pd.Timestamp(
                end_date, tz="UTC"
            )
            if start_date_within_range and end_date_within_range:
                return timed_attributes.loc[i]

        raise TimedAttributeRangeError(
            "No time link matching range",
            from_name=from_name,
            from_nodeuuid=from_nodeuuid,
            to_nodetype=to_nodetype,
            start_date=start_date,
            end_date=end_date,
        )

    def get_dma_data(site: pd.DataFrame) -> pd.DataFrame:
        dma_data = read_timed_links(
            from_name=site["name"],
            from_nodeuuid=site["nodeuuid"],
            to_nodetype="dma",
            relationship=LinkRelationship.ANCESTOR,
            attributes=["name"],
            valve_terminal=ValveTerminalOption.NONE,  # doesn't matter for DMA data
        )

        if not dma_data.empty:
            if (
                dma_data["name"] == "outside of fieldlab"
                or dma_data["name"] == "UNKNOWN DMA"
            ):
                raise NotInFieldLabError(
                    "DMA is explicitly outside of field lab.",
                    name=site["name"],
                    nodeuuid=site["nodeuuid"],
                )

        return dma_data

    def read_sensor_data(
        site_name: str,
        device_nodeuuid: str,
        device_kind: DeviceKind,
        valve_terminal: ValveTerminalOption,
    ):
        column = data_column(
            site_name=site_name, device_kind=device_kind, valve_terminal=valve_terminal
        )
        read_in_sensor_data = db.frame(
            f"read from {start_date} to {end_date} data {column} from {device_nodeuuid} resolution +0:15"
        )

        if read_in_sensor_data.empty:
            raise NoSensorDataForTimeHorizon(
                "No sensor data found for provided time horizon",
                data_kind=data_kind,
                site_name=site_name,
                device_nodeuuid=device_nodeuuid,
                device_kind=device_kind,
                start_date=start_date,
                end_date=end_date,
            )

        return read_in_sensor_data

    def concat_sensor_data(
        sensor_data: pd.DataFrame,
        site_name: str,
        site_nodeuuid: str,
        site_internal_id: str,
        device_kind: DeviceKind,
        site_gpslocn: tuple,
        fallback_rows: pd.DataFrame,
        valve_terminal: ValveTerminalOption,
    ) -> pd.DataFrame:
        try:
            match data_kind:
                case SensorDataKind.PRESSURE:
                    try:
                        device = read_timed_links(
                            from_name=site_name,
                            from_nodeuuid=site_nodeuuid,
                            to_nodetype=device_kind.sensor_nodetype(
                                data_kind=data_kind
                            ),
                            relationship=LinkRelationship.DESCENDENT,
                            attributes=["name", "nodeuuid"],
                            valve_terminal=valve_terminal,
                        )
                        if device.empty:
                            logger.error("No sensor data found for %s", site_name)
                            return sensor_data
                        try:
                            installation = read_timed_links(
                                from_name=device["name"],
                                from_nodeuuid=device["nodeuuid"],
                                to_nodetype="installation",
                                relationship=LinkRelationship.PARENT,
                                attributes=["nodeuuid", "ground_offset"],
                                valve_terminal=ValveTerminalOption.NONE,
                            )
                            ground_offset = installation["ground_offset"]
                            if pd.notna(ground_offset):
                                logger.info("Successfully captured ground_offset %.2f for %s", ground_offset, site_name)
                        except (TimedAttributeRangeError, TimedAttributeReadError):
                            # set ground_offset to None so we pull it from the spreadsheet
                            ground_offset = None
                    except (TimedAttributeRangeError, TimedAttributeReadError):
                        logger.error("Exception loading sensor data for %s", site_name)
                        # this device kind doesn't have a valid time linked relationship
                        # to the site, move onto the next device.
                        return sensor_data
                case SensorDataKind.FLOW:
                    device = read_timed_links(
                        from_name=site_name,
                        from_nodeuuid=site_nodeuuid,
                        to_nodetype=device_kind.sensor_nodetype(data_kind=data_kind),
                        relationship=LinkRelationship.DESCENDENT,
                        attributes=["nodeuuid"],
                        valve_terminal=valve_terminal,
                    )
        except (TimedAttributeRangeError, TimedAttributeReadError): # TODO: redundant
            # this device kind doesn't have a valid time linked relationship
            # to the site.
            return sensor_data

        device_nodeuuid = device["nodeuuid"]

        try:
            read_in_sensor_data = read_sensor_data(
                site_name=site_name,
                device_nodeuuid=device_nodeuuid,
                device_kind=device_kind,
                valve_terminal=valve_terminal,
            )
            times = read_in_sensor_data["time"]
            column = data_column(
                site_name=site_name,
                device_kind=device_kind,
                valve_terminal=valve_terminal,
            )
            sensor_data = read_in_sensor_data[f"{column}_mean"]
        except NoSensorDataForTimeHorizon as error:
            logger.debug("No sensor data found for current device: %s", error)
            times = [pd.NA]
            sensor_data = [pd.NA]

        current_device_data = pd.DataFrame(columns=columns)
        current_device_data["datetime"] = times
        current_device_data["site_name"] = site_name
        current_device_data["site_nodeuuid"] = site_nodeuuid
        current_device_data["site_internal_id"] = site_internal_id
        current_device_data["device_kind"] = device_kind.to_str()

        longitude, latitude, elevation = site_gpslocn
        current_device_data["longitude"] = longitude
        current_device_data["latitude"] = latitude

        if data_kind == SensorDataKind.PRESSURE:
            if elevation == 0:
                logging.error(
                    "Using device_table elevation for %s device_kind=%s internal_id=%s",
                    site_name,
                    device_kind,
                    site_internal_id,
                )
                elevation = fallback_rows["Elev. (meas)"].unique()
                if len(elevation) > 1:
                    raise ValueError(
                        "Multiple elevations for site %s device_kind=%s internal_id=%s",
                        site_name,
                        device_kind,
                        site_internal_id,
                    )
                elevation = elevation[0]

            current_device_data["elevation"] = elevation

        current_device_data[sensor_data_column] = sensor_data

        if data_kind == SensorDataKind.PRESSURE:
            if pd.isna(ground_offset):
                logging.error(
                    "Using device_table ground_offset for %s device_kind=%s",
                    site_name,
                    device_kind,
                )
                ground_offset = fallback_rows["Ground offset [m]"].unique()
                if site_name in HARDCODED_GROUND_OFFSET_MAP.keys():
                    ground_offset = ground_offset[
                        ground_offset == HARDCODED_GROUND_OFFSET_MAP[site_name]
                    ]
                elif len(ground_offset) > 1:
                    raise ValueError(
                        "Multiple ground offsets for site %s device_kind=%s",
                        site_name,
                        device_kind,
                    )
                ground_offset = ground_offset[0]

            current_device_data["ground_offset"] = ground_offset

        return pd.concat([data, current_device_data], ignore_index=True)

    # TODO: update column names
    columns = [
        "datetime",
        "site_name",
        "site_nodeuuid",
        "site_internal_id",
        "longitude",
        "latitude",
        "device_kind",
    ]
    if data_kind is SensorDataKind.PRESSURE:
        columns.extend(["ground_offset", "elevation"])

    # TODO: update to StrEnum for column appending.
    sensor_data_column = ""
    match data_kind:
        case SensorDataKind.PRESSURE:
            sensor_data_column = "pressure"
        case SensorDataKind.FLOW:
            sensor_data_column = "flow"
        case _:
            raise ValueError(f"Unexpected data_kind: {data_kind}")
    columns.append(sensor_data_column)

    data = pd.DataFrame(columns=columns)

    sites = db.frame(
        f'get name, nodeuuid, internal_id, inlet_id, outlet_id, gpslocn from "{FIELDLAB_ROOT_NODE_NAME}">>site'
    )

    for _, site in sites.iterrows():
        # fetch DMA data to ensure site device belongs to a DMA that's in the
        # field lab.

        try:
            _ = get_dma_data(site=site)
        except NotInFieldLabError:
            logger.exception("Omitting site due to exception fetching DMA data.")
            continue
        except TimedAttributeReadError as error:
            # Timed links aren't fully implemented for DMA ancestors; this
            # exception doesn't necessary imply the current node isn't in
            # the field lab.
            logger.debug(
                "Continuing execution despite encountered exception fetching DMA data: %s",
                error,
            )
        except TimedAttributeRangeError as error:
            # Timed links aren't fully implemented for DMA ancestors; this
            # exception doesn't necessary imply the current node isn't in
            # the field lab.
            logger.debug(
                "Continuing execution despite encountered exception fetching DMA data: %s",
                error,
            )

        if pd.notna(site["gpslocn"]):
            site_gpslocn = ast.literal_eval(site["gpslocn"])
        else:
            site_gpslocn = None

        match data_kind:
            case SensorDataKind.PRESSURE:
                device_column = "Device Type"
            case SensorDataKind.FLOW:
                device_column = "Logger Type"

        device_table["BWFL ID"] = device_table["BWFL ID"].str.strip()
        device_table[device_column] = device_table[device_column].str.strip()

        terminals = []
        if data_kind == SensorDataKind.PRESSURE and pd.notna(site["inlet_id"]):
            terminals.append(ValveTerminalOption.INLET)
        if data_kind == SensorDataKind.PRESSURE and pd.notna(site["outlet_id"]):
            terminals.append(ValveTerminalOption.OUTLET)
        if len(terminals) == 0:
            terminals.append(ValveTerminalOption.NONE)

        for terminal in terminals:
            match terminal:
                case ValveTerminalOption.INLET:
                    site_name = f"{site["name"]} Inlet"
                    internal_id = site["inlet_id"]
                case ValveTerminalOption.OUTLET:
                    site_name = f"{site["name"]} Outlet"
                    internal_id = site["outlet_id"]
                case ValveTerminalOption.NONE:
                    site_name = site["name"]
                    internal_id = site["internal_id"]

            # workaround
            if (site["name"] == "Coldharbour Lane PRV" ):
                match data_kind:
                    case SensorDataKind.PRESSURE:
                        match terminal:
                            case ValveTerminalOption.INLET:
                                internal_id = "733663794-733663782"
                            case ValveTerminalOption.OUTLET:
                                internal_id = "733663782-656061690"
                            case _:
                                ValueError("Unexpected")
                    case SensorDataKind.FLOW:
                        internal_id = "733663782"
            elif (
                site["name"] == "Snowdon Road DBV" and data_kind == SensorDataKind.FLOW
            ):
                internal_id = "623990497_2"
            elif site["name"] == "Stoke Lane PRV" and data_kind == SensorDataKind.FLOW:
                internal_id = "620104099_2"
            elif site["name"] == "Woodland Way PRV":
                if data_kind == SensorDataKind.FLOW:
                    internal_id = "644926906_2"
                if terminal == ValveTerminalOption.INLET:
                    internal_id = "672922316"

            # match on BWFL ID due to missing internal IDs in spreadsheet.
            # although BWFL 9i matches on Asset ID, the `i` variant isn't in
            # the spreadsheet.
            if site_name in ["BW4", "BW12", "BW9", "BWFL 9i (CP)"]:
                # explicity excluding Bw sites in favor of the new PRV
                # database structure.
                continue
            elif data_kind == SensorDataKind.PRESSURE and "wastemeter" in site_name:
                # no need for wastemeters in pressure residuals.
                continue
            if data_kind == SensorDataKind.PRESSURE and site_name in [
                "BWFL_A09",
                "BWFL_A09i",
                "BWFL 27",
                "BWFL 28",
                "BWFL 28i",
                "BWFL 29",
                "BWFL 29i",
                "BWFL 29M",
                "BWFL 29Mi",
                "BWFL 45",
                "Lancelot Rd (next to Stoke Lane PRV)",
            ]:
                rows = device_table[device_table["BWFL ID"] == site_name]
            elif (
                data_kind == SensorDataKind.PRESSURE
                and site_name in PRESSURE_SITE_NAME_BWFL_ID_MAP.keys()
            ):
                rows = device_table[
                    device_table["BWFL ID"] == PRESSURE_SITE_NAME_BWFL_ID_MAP[site_name]
                ]
            elif (
                data_kind == SensorDataKind.PRESSURE
                and site["name"] in PRESSURE_PRV_SITE_NAME_BWFL_ID_INLET_MAP.keys()
            ):
                rows = device_table[
                    device_table["BWFL ID"]
                    == PRESSURE_PRV_SITE_NAME_BWFL_ID_INLET_MAP[site["name"]]
                ]
            elif (
                data_kind == SensorDataKind.PRESSURE
                and site["name"] in PRESSURE_PRV_SITE_NAME_BWFL_ID_OUTLET_MAP.keys()
            ):
                rows = device_table[
                    device_table["BWFL ID"]
                    == PRESSURE_PRV_SITE_NAME_BWFL_ID_OUTLET_MAP[site["name"]]
                ]
            # TODO: check wastemeter_2297
            elif (
                data_kind == SensorDataKind.FLOW
                and site_name in FLOW_SITE_NAME_BWFL_ID_MAP.keys()
            ):
                rows = device_table[
                    device_table["BWFL ID"] == FLOW_SITE_NAME_BWFL_ID_MAP[site_name]
                ]
            else:
                rows = device_table[device_table["Asset ID"] == internal_id]
            if rows.empty:
                logger.error(
                    "Omitting current site missing from device table: data_kind=%s, name=%s, internal_id=%s",
                    data_kind.to_str(),
                    site_name,
                    internal_id,
                )
                continue

            if len(rows["BWFL ID"].dropna().unique()) > 1:
                logging.error(
                    "Asset ID %s matches to multiple BWFL IDs at site %s",
                    internal_id,
                    site_name,
                )

            if pd.isna(rows[device_column].unique()[0]):
                logging.error(
                    "Null device at site %s, internal_id=%s",
                    site_name,
                    internal_id,
                )
                continue

            device_kinds = np.array(
                [DeviceKind.from_str(raw) for raw in rows[device_column]]
            )

            if len(set(device_kinds)) > 1:
                raise ValueError(
                    "Asset ID %s matches to multiple Device types at site %s",
                    internal_id,
                    site_name,
                )

            device_kind = device_kinds[0]

            fallback_rows = rows[
                rows[device_column].apply(DeviceKind.from_str) == device_kind
            ]

            data = concat_sensor_data(
                sensor_data=data,
                site_name=site_name,
                site_nodeuuid=site["nodeuuid"],
                site_internal_id=internal_id,
                device_kind=device_kind,
                site_gpslocn=site_gpslocn,
                fallback_rows=fallback_rows,
                valve_terminal=terminal,
            )

    db.close()
    # data["site_internal_id"] = data["site_internal_id"].astype(str)
    return data
