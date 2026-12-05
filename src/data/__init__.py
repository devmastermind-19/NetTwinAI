"""Data loading, schema inspection, feature mapping, and demo dataset utilities."""

from src.data.schema import (
    ColumnMapping,
    DatasetInspection,
    inspect_dataframe,
    suggest_column_mapping,
    validate_mapping,
)
from src.data.loader import (
    build_target_dataframe,
    load_csv_chunked,
    save_parquet,
    load_parquet,
)
from src.data.demo_generator import (
    generate_demo_cesnet_timeseries,
    generate_demo_iot23_dataset,
    generate_demo_flow_dataset,
    materialize_demo_csvs,
)
from src.data.preprocessing import (
    PreprocessingConfig,
    PreparedDataset,
    SplitData,
    prepare_dataset,
    transform_for_inference,
    inverse_transform_targets,
)

__all__ = [
    "ColumnMapping",
    "DatasetInspection",
    "inspect_dataframe",
    "suggest_column_mapping",
    "validate_mapping",
    "build_target_dataframe",
    "load_csv_chunked",
    "save_parquet",
    "load_parquet",
    "generate_demo_cesnet_timeseries",
    "generate_demo_iot23_dataset",
    "generate_demo_flow_dataset",
    "materialize_demo_csvs",
    "PreprocessingConfig",
    "PreparedDataset",
    "SplitData",
    "prepare_dataset",
    "transform_for_inference",
    "inverse_transform_targets",
]
