import pytest

from data.child_zone import capture_group, sample_frames, voc_person_boxes


def test_capture_group_uses_recording_minute_across_cameras():
    prefix = "2020_10_22_16_33"
    assert capture_group(f"{prefix}_fall_down_sun_A_8") == prefix
    assert capture_group(f"{prefix}_fall_down_sun_b_8") == prefix
    with pytest.raises(ValueError):
        capture_group("missing_timestamp")
    assert capture_group("missing_timestamp", strict=False) == "missing_timestamp"


def test_sample_frames_sorts_numerically_and_caps_each_matched_video():
    def row(camera, frame, status="matched"):
        return {
            "video_id": f"2020_10_22_16_33_walk_{camera}",
            "match_status": status,
            "file_name": f"frame_{frame}.jpg",
        }

    rows = [row("A" if n % 2 else "a", n) for n in range(300, 0, -1)]
    rows.extend([row("B", 9), row("B", 2), row("B", 7, "missing_label")])
    expected = [f"frame_{1 + i * 300 // 33}.jpg" for i in range(33)]
    result = [r["file_name"] for r in sample_frames(rows, 33)]
    assert result == expected + ["frame_2.jpg", "frame_9.jpg"]
    with pytest.raises(ValueError, match="중복 프레임"):
        list(sample_frames([row("a", 1), row("A", 1)], 33))
    with pytest.raises(ValueError):
        list(sample_frames(rows, 0))


def test_voc_person_boxes_ignores_non_person_objects_and_embedded_filename(tmp_path):
    label = tmp_path / "from_manifest.xml"
    label.write_text("""
        <annotation><filename>different.txt</filename>
          <object><name> Person </name><bndbox><xmin>-3</xmin><ymin>4.5</ymin>
            <xmax>18</xmax><ymax>20</ymax></bndbox></object>
          <object><name>vehicle</name></object><object><name>license plate</name></object>
        </annotation>""")
    assert voc_person_boxes(label) == [[-3.0, 4.5, 18.0, 20.0]]
