from sir.progress import inr


def test_inr_picks_the_unit_after_rounding():
    assert inr(9_999_800) == "₹1 Cr"      # not "₹100 L"
    assert inr(99_950) == "₹1 L"          # not "₹100k"
    assert inr(2_500_000) == "₹25 L"
    assert inr(12_500_000) == "₹1.25 Cr"
    assert inr(99_400) == "₹99k"
