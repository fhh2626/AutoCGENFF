"""Regression checks for charge provenance and external force-field integrity."""

import json
from dataclasses import replace

import pytest
from rdkit import Chem

from autocgenff import (
    AutoCGENFFError,
    V5ForceField,
    parameterize_v5,
    read_parameters,
    read_topology,
    write_v5_stream,
)
from autocgenff.cli import main
from autocgenff.molecule import Kind
from autocgenff.v5 import type_v5
from autocgenff.v5_inputs import read_native_increments


@pytest.fixture(scope="module")
def ff():
    return V5ForceField.from_directory()


@pytest.mark.parametrize(
    "directive", ["PRIN", "PRINT", "PRINT ON", "PRIN OFF", "PRINT OFF", "PRINT -\nOFF", "PRIN -\n! comment\nON"]
)
def test_display_control_preserves_increment_section(tmp_path, directive):
    path = tmp_path / "inc.prm"
    path.write_text(
        f"BONDS\nA B 1 1 !<% .2 %>!\n{directive}\nB C 1 1 !<% .35 %>!\nEND\n",
        encoding="ascii",
    )
    model = read_native_increments(path)
    assert model.increments == {("A", "B"): (0.2,), ("B", "C"): (0.35,)}
    assert model.source_rows[("B", "C")] == (("B", "C"), 4 + directive.count("\n"))


def test_display_control_does_not_turn_ethanol_oh_into_an_analogy(ff, tmp_path):
    lines = ff.increments_path.read_text(encoding="utf-8-sig").splitlines()
    _, line = ff.charges.source_rows[("HGP1", "OG311")]
    lines.insert(line - 1, "PRINT OFF")
    path = tmp_path / "inc.prm"
    path.write_text("\n".join(lines), encoding="utf-8")
    model = read_native_increments(path)
    assert model.increments == ff.charges.increments
    result = parameterize_v5("CCO", replace(ff, charges=model, increments_path=path))
    assert result.is_complete
    assert result.atoms[2].partial_charge == pytest.approx(-0.651)
    assert result.atoms[8].partial_charge == pytest.approx(0.42)
    oh = next(t for t in result.charge_diagnostics.terms if t.term.atoms == (2, 8))
    assert oh.status == "exact" and oh.source_line == line + 1


@pytest.mark.parametrize("extra", ["!<% .3 %>!", "!<% .2 %>!", "!<% broken", "%>!"])
def test_increment_requires_one_well_formed_annotation_per_row(tmp_path, extra):
    path = tmp_path / "inc.prm"
    path.write_text(f"BONDS\nA B 1 1 !<% .2 %>! {extra}\nEND\n", encoding="ascii")
    with pytest.raises(AutoCGENFFError, match=r"inc\.prm:2:"):
        read_native_increments(path)


def test_identical_repeat_mass_is_accepted(tmp_path):
    path = tmp_path / "test.rtf"
    path.write_text("MASS 1 CL 35.453 Cl\nMASS 2 CL 35.453 CL\nRESI A 0\nEND\n", encoding="ascii")
    topology = read_topology(path)
    assert topology.elements == {"CL": "Cl"} and topology.masses == {"CL": 35.453}


@pytest.mark.parametrize("second", ["12.011", "35.453 C", "35.453"])
def test_conflicting_mass_records_cannot_inherit_stale_elements(tmp_path, second):
    path = tmp_path / "test.rtf"
    path.write_text(f"MASS 1 CL 35.453 Cl\nMASS 2 CL {second}\nRESI A 0\nEND\n", encoding="ascii")
    with pytest.raises(AutoCGENFFError, match=r"test\.rtf:2:.*MASS.*CL"):
        read_topology(path)


@pytest.mark.parametrize(
    ("section", "row"),
    [
        ("NBFIX", "* CL -.typo 3"),
        ("NBFIX", "* CL -.2 bad"),
        ("NONB", "* 0 -.typo 3"),
        ("NONB", "* 0 -.typo -\n3 0 -.1 2"),
        ("NBFIX", "* CL -.typo -\n3"),
    ],
)
def test_malformed_bare_star_override_is_not_silently_skipped(tmp_path, section, row):
    path = tmp_path / "test.prm"
    path.write_text(f"BONDS\nA B 1 2\n{section}\n{row}\nEND\n", encoding="ascii")
    with pytest.raises(AutoCGENFFError, match=r"test\.prm:4:.*invalid"):
        read_parameters(path)


@pytest.mark.parametrize(
    "body", ["* CGenFF: version 5.0\nCL A -.2 3", "CL -\n* Version 5.0\nA -.2 3", "* Version 5.0\nCL A -.2 3"]
)
def test_bare_star_titles_do_not_break_nbfix(tmp_path, body):
    path = tmp_path / "test.prm"
    path.write_text(f"NBFIX\n{body}\nEND\n", encoding="ascii")
    match = read_parameters(path).match(Kind.NBFIX, ("CL", "A"))
    assert match.records[0].values == (-0.2, 3.0)


@pytest.mark.parametrize("section, row", [("NBFIX", "* CL typo 3"), ("NONB", "* typo -.2 3")])
def test_bad_first_numeric_field_is_rejected_at_every_line_break(tmp_path, section, row):
    path = tmp_path / "test.prm"
    tokens = row.split()
    for i in range(len(tokens)):
        body = row if i == 0 else " ".join(tokens[:i]) + " -\n" + " ".join(tokens[i:])
        path.write_text(f"NBFIX\nX X -.1 2\n{section}\n{body}\nEND\n", encoding="ascii")
        with pytest.raises(AutoCGENFFError, match=r"test\.prm:4:.*invalid"):
            read_parameters(path)


def test_balanced_total_cannot_hide_two_claims_on_one_iminium(tmp_path, capsys):
    # A missing carbocation seed balances a duplicated iminium seed in one component.
    smiles = "[CH2+]CC=[N+]=C"
    typed = type_v5(smiles)
    assert sum(a.rule_charge for a in typed.atoms) == sum(a.formal_charge for a in typed.atoms) == 2
    with pytest.raises(AutoCGENFFError, match="source.*3"):
        parameterize_v5(smiles, tmp_path / "absent")
    output = tmp_path / "bad.str"
    code = main(["assign-v5", "--smiles", smiles, "--stream", str(output)])
    assert code == 2 and not output.exists()
    assert "source" in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.parametrize("smiles", ["Nc1ccc(CC=[N+]=C)c[nH+]1", "C1CCCC1C2=[NH+]CC(CC=[N+]=C)C2"])
def test_ring_cation_cannot_mask_duplicate_seed(smiles, tmp_path):
    with pytest.raises(AutoCGENFFError, match="preserve formal charge"):
        parameterize_v5(smiles, tmp_path / "absent")


def test_ambiguous_iminium_source_does_not_use_an_arbitrary_nitrogen(tmp_path):
    # The central carbon of N+=C=N+ has two eligible sources.
    smiles = "NC(N)=[N+]=C=[NH2+]"
    typed = type_v5(smiles)
    assert typed.atoms[4].rule_charge == 1 and typed.atoms[4].seed_source is None
    with pytest.raises(AutoCGENFFError, match="unresolved positive seed source at atom 4"):
        parameterize_v5(smiles, tmp_path / "absent")


def test_ring_iminium_seed_preserves_type_and_neutral_control(ff):
    charged = parameterize_v5("C1CCCC1C2=[NH+]CCC2", ff)
    assert charged.is_complete and charged.atoms[5].atom_type == "CG2R57"
    assert [(a.index, a.seed_source) for a in charged.atoms if a.rule_charge] == [(5, 6)]
    neutral = type_v5("C1CCCC1C2=NCCC2")
    assert neutral.types[5] == "CG2R57" and not any(a.rule_charge for a in neutral.atoms)


@pytest.mark.parametrize("tail", ["[nH]", "o", "s"])
def test_fused_ring_nitrogen_keeps_its_own_seed(ff, tail):
    result = parameterize_v5(f"C1CCCC1c2[n+]3ccccc3c{tail}2", ff)
    assert result.is_complete
    assert result.atoms[5].atom_type == "CG2R57"
    assert result.atoms[6].atom_type == "NG2RC0"
    assert [(a.index, a.seed_source) for a in result.atoms if a.rule_charge] == [(6, 6)]


def test_aminopyridinium_both_in_ring_bond_orders():
    # Explicit Kekulé graphs avoid depending on the RDKit version's choice of orientation.
    from autocgenff.v5 import _prepare_v5, _profile
    from autocgenff.v5._engine import type_perception
    from autocgenff.v5._perception import perceive

    p = perceive(_prepare_v5("Nc1cccc[nH+]1"))
    for order in (1, 2):
        for i, j in ((1, 6), (6, 5), (5, 4), (4, 3), (3, 2), (2, 1)):
            p.orders[i][j] = p.orders[j][i] = order
            order = 3 - order
        typed = type_perception(_profile(), p)
        assert [(i, a.seed_source) for i, a in enumerate(typed) if a.rule_charge] == [(1, 6)]


def test_aminopyridinium_drawings_agree_on_seed_and_charges(ff):
    first = parameterize_v5("Nc1cccc[nH+]1", ff)
    second = parameterize_v5("[NH2+]=C1C=CC=CN1", ff)
    assert first.is_complete and second.is_complete
    for result, source in ((first, 6), (second, 0)):
        assert [(a.index, a.seed_source) for a in result.atoms if a.rule_charge] == [(1, source)]
    assert [a.atom_type for a in first.atoms] == [a.atom_type for a in second.atoms]
    assert first.charge_diagnostics.charges == pytest.approx(second.charge_diagnostics.charges)
    mol = Chem.AddHs(Chem.MolFromSmiles("Nc1cccc[nH+]1"))
    perm = list(reversed(range(mol.GetNumAtoms())))
    reordered = parameterize_v5(Chem.RenumberAtoms(mol, perm), ff)
    assert reordered.atoms[perm.index(1)].seed_source == perm.index(6)
    assert [a.partial_charge for a in reordered.atoms] == pytest.approx(
        [first.atoms[i].partial_charge for i in perm]
    )
    # Two competing amino arms must not be resolved by atom order.
    with pytest.raises(AutoCGENFFError, match="preserve formal charge"):
        parameterize_v5("Nc1cccc(N)[nH+]1", ff)


def test_conjugated_carbodiimide_is_invariant_to_atom_renumbering(ff):
    mol = Chem.AddHs(Chem.MolFromSmiles("NC(=[NH2+])N=C=N"))
    order = list(range(mol.GetNumAtoms()))
    expected = parameterize_v5(mol, ff)
    assert expected.is_complete and expected.atoms[4].atom_type == "CG2N2"
    for perm in (order[::-1], order[::2] + order[1::2]):
        result = parameterize_v5(Chem.RenumberAtoms(mol, perm), ff)
        assert result.is_complete
        assert [a.atom_type for a in result.atoms] == [expected.atoms[i].atom_type for i in perm]
        assert [a.partial_charge for a in result.atoms] == pytest.approx(
            [expected.atoms[i].partial_charge for i in perm]
        )


def test_changed_lone_pair_nonbonded_parameters_block_stream(ff, tmp_path):
    path = tmp_path / "base.prm"
    text = ff.parameters.source.read_text(encoding="utf-8-sig")
    path.write_text(text, encoding="utf-8")
    result = parameterize_v5("Clc1ccccc1", replace(ff, parameters=read_parameters(path)))
    dest = tmp_path / "lig.str"
    write_v5_stream(result, dest)
    previous = dest.read_bytes()
    rows = text.splitlines()
    line = next(i for i, row in enumerate(rows) if row.split()[:1] == ["LPH"])
    rows[line] = "LPH 0 -0.25 2.5"
    path.write_text("\n".join(rows), encoding="utf-8")
    with pytest.raises(AutoCGENFFError, match="NONBONDED.*LPH"):
        write_v5_stream(result, dest)
    assert dest.read_bytes() == previous
