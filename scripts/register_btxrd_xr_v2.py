"""Register the locally verified XR v2 package without replacing any prior release."""

import tempfile
from pathlib import Path

from build_btxrd_xr_v2 import NAME, RELEASES, RUN, SHARED, build

from finetune_data_lab.fracatlas_benchmark import _publish
from finetune_data_lab.rrg import (
    file_sha,
    register_release,
    require,
    verify_report_release,
)
from finetune_data_lab.storage import RunLock, read_json, write_json

PIN = "78de91e444b0fd4fb0a53d71a54c75aadbdb4bf93024892a1098b1e427b76adb"


def main():
    with RunLock(RUN):
        stage, target = RUN / "package", RELEASES / NAME
        receipt = target.with_suffix(".validation.json")
        require(not target.exists() and not target.is_symlink() and not stage.is_symlink(), "Version already exists")
        report = RUN / "framework" / "report.json"
        validation = read_json(report)
        require(validation["status"] == "passed" and validation["package_manifest_sha256"] == PIN,
                "Unexpected validation identity")
        checks = {}
        for key in ("trl", "llamafactory"):
            entry = validation["frameworks"][key]
            real = entry["real_export"]
            require(entry["status"] == "passed" and entry["framework"] == key and entry["training_started"] is False
                    and real["samples"] == real["images"] == real["whole_image_pixel_checks"] == 3188
                    and all(real[k] is True for k in ("prompt_mask_verified", "image_mask_verified", "padding_mask_verified",
                                                       "answer_boundary_verified", "no_truncation", "all_selected_rows_covered")),
                    "Incomplete real preprocessing")
            checks[key] = {k: v for k, v in real.items() if not isinstance(v, (list, dict))}
        result = verify_report_release(stage)
        require(result["manifest_sha256"] == PIN, "Unexpected candidate")
        value = {"manifest_sha256": PIN, "status": "partial", "splits": result["counts"],
                 "frameworks": checks, "framework_report_sha256": file_sha(report),
                 "source_replay": "exact_match", "clinical_validation": False,
                 "limitations": ["unknown_patient_identity", "synthetic_reports", "no_external_malignant_validation"]}
        with tempfile.TemporaryDirectory(dir=RUN) as tmp:
            replay = Path(tmp)
            build(replay)
            require(file_sha(replay / "manifest.json") == PIN, "Source replay differs from the verified candidate")
            if receipt.exists():
                require(not receipt.is_symlink() and read_json(receipt) == value, "Conflicting release receipt")
            else:
                pending = replay / receipt.name
                write_json(pending, value)
                _publish(pending, receipt)
            _publish(stage, target)
        register_release(SHARED, target, asset_id="bone_tumor_btxrd_xr_rrg_v2",
                         purpose="train_only_source_annotation_rrg", license_name="CC-BY-4.0")
        print(target, result)


if __name__ == "__main__":
    main()
