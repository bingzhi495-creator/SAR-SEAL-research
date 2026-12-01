"""Admit all remaining complete products that passed the original geometry check."""
from admit import ROOT, OUT, load, save


def main():
    audit = load(OUT/"admission.json")
    index = load(ROOT/"intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    selections = []
    for row in audit["ranked"]:
        if row["touches_early_94"] or row["touches_development_311"]:
            continue
        product = row["product"]
        ids = sorted((k for k,s in index.items() if s==product),key=int)
        assert len(ids)==row["n_chips"]
        date = product.split("_")[5][:8]
        folder = OUT if product==audit["selected"] else OUT/"additional"/date
        path = folder/"private/selection.json"
        record = dict(product=product,chart_ids=ids)
        if path.exists():
            assert record == load(path)
        else:
            save(path,record)
        selections.append(dict(product=product,n_chips=len(ids),folder=str(folder.relative_to(OUT)).replace("\\","/")))
    assert len(selections)==4
    save(OUT/"expanded_admission.json",dict(selection_rule="all four eligible complete products",products=selections))


if __name__=="__main__":
    main()
