"""OCR-APT 入/出关系度数与时间特征。

参考 CoDS-GCS/OCR-APT d927daf6 src/encode_to_PyG.py（Apache-2.0）。
保留作者计算顺序、去零列、L2 与 MinMax 归一化；关系词表由本项目图输入提供。
"""

from datetime import datetime
import pandas as pd
from sklearn.preprocessing import normalize, MinMaxScaler


def feature_engineering(graph_df, edge_types, args, ordered_relations):
    all_nodes_uuid = set(
        graph_df["source-id"].unique().tolist()
        + graph_df["destination-id"].unique().tolist()
    )
    sorted_edge_types = [
        direction + relation
        for relation in ordered_relations
        for direction in ("out_", "in_")
    ]
    edge_types_dic = {edge: 0 for edge in sorted_edge_types}
    x_list = {node: edge_types_dic.copy() for node in all_nodes_uuid}
    if args.dataset == "optc":
        date_format = "%Y-%m-%d %H:%M:%S.%f"
    dict_columns = {elem: idx for (idx, elem) in enumerate(graph_df.columns.tolist())}
    for row in graph_df.itertuples(index=False):
        src_uuid = str(row[dict_columns["source-id"]])
        dst_uuid = str(row[dict_columns["destination-id"]])
        edge_type = str(row[dict_columns["edge-type"]]).replace("EVENT_", "").lower()
        if args.dataset == "optc":
            edge_time = datetime.strptime(row[dict_columns["timestamp"]], date_format)
        else:
            edge_time = row[dict_columns["timestamp"]]
        x_list[src_uuid][str("out_" + edge_type)] += 1
        x_list[dst_uuid][str("in_" + edge_type)] += 1
        if args.get_timestamps_features:
            if "event_timestamp_lst" in x_list[src_uuid].keys():
                x_list[src_uuid]["event_timestamp_lst"].append(edge_time)
            else:
                x_list[src_uuid]["event_timestamp_lst"] = [edge_time]
            if "event_timestamp_lst" in x_list[dst_uuid].keys():
                x_list[dst_uuid]["event_timestamp_lst"].append(edge_time)
            else:
                x_list[dst_uuid]["event_timestamp_lst"] = [edge_time]
    if args.get_timestamps_features:
        second_threshold = 1.0
        for node_uuid in x_list.keys():
            if len(x_list[node_uuid]["event_timestamp_lst"]) > 1:
                x_list[node_uuid]["event_timestamp_lst"].sort()
                event_timestamps = pd.Series(x_list[node_uuid]["event_timestamp_lst"])
                gaps_durations = event_timestamps.diff().dropna()
                if args.dataset == "optc":
                    gaps_durations_sec = gaps_durations.dt.total_seconds()
                elif args.host in ["SimulatedW10", "SimulatedWS12"]:
                    gaps_durations_sec = gaps_durations / 1000
                else:
                    gaps_durations_sec = gaps_durations / 1000000000
                if args.get_cumulative_active_time:
                    active_durations = gaps_durations_sec[
                        gaps_durations_sec < second_threshold
                    ]
                    idle_durations = gaps_durations_sec[
                        gaps_durations_sec >= second_threshold
                    ]
                else:
                    idle_durations = gaps_durations_sec
                if args.get_idle_time:
                    if len(idle_durations) > 0:
                        x_list[node_uuid]["avg_idle_time"] = int(
                            round(idle_durations.mean())
                        )
                        x_list[node_uuid]["max_idle_time"] = int(
                            round(idle_durations.max())
                        )
                        x_list[node_uuid]["min_idle_time"] = int(
                            round(idle_durations.min())
                        )
                    else:
                        x_list[node_uuid]["avg_idle_time"] = 0
                        x_list[node_uuid]["max_idle_time"] = 0
                        x_list[node_uuid]["min_idle_time"] = 0
                if args.get_cumulative_active_time:
                    if len(active_durations) > 0:
                        x_list[node_uuid]["cumulative_active_time"] = int(
                            round(active_durations.sum())
                        )
                    else:
                        x_list[node_uuid]["cumulative_active_time"] = 0
                if args.get_lifespan:
                    x_list[node_uuid]["lifespan"] = int(round(gaps_durations_sec.sum()))
            else:
                if args.get_idle_time:
                    x_list[node_uuid]["avg_idle_time"] = 0
                    x_list[node_uuid]["max_idle_time"] = 0
                    x_list[node_uuid]["min_idle_time"] = 0
                if args.get_cumulative_active_time:
                    x_list[node_uuid]["cumulative_active_time"] = 0
                if args.get_lifespan:
                    x_list[node_uuid]["lifespan"] = 0
            del x_list[node_uuid]["event_timestamp_lst"]
    x_list_df = pd.DataFrame.from_dict(x_list, orient="index")
    x_list_df = x_list_df.loc[:, (x_list_df != 0).any(axis=0)]
    del x_list
    if args.timestamps_in_minutes:
        timeFeatures_to_scale = []
        if args.get_idle_time:
            timeFeatures_to_scale.extend(
                ["max_idle_time", "min_idle_time", "avg_idle_time"]
            )
        if args.get_cumulative_active_time:
            timeFeatures_to_scale.append("cumulative_active_time")
        if args.get_lifespan:
            timeFeatures_to_scale.append("lifespan")
        if len(timeFeatures_to_scale) > 0:
            x_list_df[timeFeatures_to_scale] = x_list_df[timeFeatures_to_scale] / 60
    x_list_df = x_list_df.reset_index()
    x_list_df.rename(columns={"index": "node_uuid"}, inplace=True)
    if args.fill_with_mean:
        print("Fill nan with mean")
        mean_features = x_list_df.loc[:, x_list_df.columns != "node_uuid"].mean()
        x_list_df = x_list_df.fillna(mean_features)
    else:
        print("Fill nan with 0")
        x_list_df = x_list_df.fillna(0)
    if args.normalize_features:
        sorted_edge_types = [
            action for action in sorted_edge_types if action in x_list_df.columns
        ]
        timestamp_features = [
            column
            for column in x_list_df.columns
            if column not in sorted_edge_types and column != "node_uuid"
        ]
        normalized_x_list_df = x_list_df[["node_uuid"]]
        normalized_data = normalize(x_list_df[sorted_edge_types], norm="l2", axis=1)
        normalized_x_list_df[sorted_edge_types] = pd.DataFrame(
            normalized_data, columns=sorted_edge_types
        )
        if args.get_idle_time or args.get_cumulative_active_time or args.get_lifespan:
            scaler = MinMaxScaler()
            normalized_x_list_df[timestamp_features] = pd.DataFrame(
                scaler.fit_transform(x_list_df[timestamp_features]),
                columns=timestamp_features,
            )
        del x_list_df
        x_list_df = normalized_x_list_df
    print("Total Number of features:", len(x_list_df.columns) - 1)
    print("Extracted features:", x_list_df.columns)
    return x_list_df
