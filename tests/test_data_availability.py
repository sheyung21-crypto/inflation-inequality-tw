from scripts.verify_external import availability_audit


def test_data_availability_audit_covers_required_boundary():
    result = availability_audit(write_outputs=False)

    assert result["sources_audited"] == 28
    assert result["jurisdictions_audited"] == 22
    assert result["finest_public_quintile_categories"] == 19
    assert result["microdata_questionnaire_categories"] == 52
    assert result["finer_public_data_found"] is True
