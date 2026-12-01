"""Lean definitions for exact model, inputs and witnesses."""

from fractions import Fraction


def q(value):
    value = Fraction(value)
    if value.denominator == 1:
        return f"({value.numerator} : ℚ)"
    return f"(Rat.divInt ({value.numerator}) {value.denominator})"


def listing(items):
    return "[" + ", ".join(items) + "]"


def affine(row, prefix):
    weights, bias = row
    chunks = [listing(q(x) for x in weights[i:i + 64]) for i in range(0, len(weights), 64)]
    terms = [f"def {prefix}_w{i} : List ℚ := {chunk}" for i, chunk in enumerate(chunks)]
    weights_term = " ++ ".join(f"{prefix}_w{i}" for i in range(len(chunks))) or "[]"
    terms.append(f"def {prefix} : Affine := ⟨{weights_term}, {q(bias)}⟩")
    return "\n".join(terms)


def model_module(layers, model_hash):
    namespace = "Model_" + model_hash
    lines = ["import CertifiedMNIST.Network", "", "namespace CertifiedMNIST." + namespace, ""]
    for i, layer in enumerate(layers):
        for j, row in enumerate(layer):
            lines.append(affine(row, f"layer{i}_row{j}"))
        rows = listing(f"layer{i}_row{j}" for j in range(len(layer)))
        lines.append(f"def layer{i} : List Affine := {rows}\n")
    network = f".output layer{len(layers) - 1}"
    for i in reversed(range(len(layers) - 1)):
        network = f".hidden layer{i} ({network})"
    lines.extend([f"def trainedModel : Network := {network}", "", "end CertifiedMNIST." + namespace, ""])
    return namespace, "\n".join(lines)


def proof_module(doc, certificate_hash, theorem_name, split_checks=False):
    model_namespace = "Model_" + doc["model_sha256"]
    namespace = "Example_" + certificate_hash
    lp = doc["method"] == "lp_dual_residual"
    if split_checks:
        if lp or len(doc["layer_bounds"]) != 1:
            raise ValueError("Split checks require backward bounds for a one-hidden-layer MLP")
        namespace += "_Split"
    library = "NetworkLP" if lp else "Soundness"
    lines = [
        f"import CertifiedMNIST.{library}",
        f"import Generated.{model_namespace}",
        "", f"namespace CertifiedMNIST.{namespace}",
        f"open CertifiedMNIST.{model_namespace}",
        "", "set_option maxRecDepth 8192", "set_option maxHeartbeats 0", "",
    ]
    # The clipping rule is checked against this exact rational center.
    for i in range(0, len(doc["image"]), 64):
        part = listing(q(x) for x in doc["image"][i:i + 64])
        lines.append(f"def imagePart{i // 64} : List ℚ := {part}")
    parts = " ++ ".join(f"imagePart{i // 64}" for i in range(0, len(doc["image"]), 64))
    lines.extend([
        f"def image : List ℚ := {parts}",
        f'def epsilon : ℚ := {q(doc["epsilon"])}',
        f'def label : Fin 10 := {doc["label"]}',
    ])
    for i in range(0, len(doc["input_bounds"]), 64):
        part = listing(f"⟨{q(lo)}, {q(hi)}⟩" for lo, hi in doc["input_bounds"][i:i + 64])
        lines.append(f"def inputPart{i // 64} : Box := {part}")
    input_parts = " ++ ".join(f"inputPart{i // 64}" for i in range(0, len(doc["input_bounds"]), 64))
    for i, (layer, slopes) in enumerate(zip(doc["layer_bounds"], doc["relaxation_parameters"], strict=True)):
        witnesses = listing(f"⟨⟨{q(lo)}, {q(hi)}⟩, {q(slope)}⟩"
                            for (lo, hi), slope in zip(layer, slopes, strict=True))
        lines.append(f"def pre{i} : List NeuronWitness := {witnesses}")
    pre_terms = listing(f"pre{i}" for i in range(len(doc["layer_bounds"])))
    if lp:
        classes = []
        for cls in doc["class_certificates"]:
            j = cls["competitor"]
            multipliers = cls["multipliers"]
            chunks = []
            for i in range(0, len(multipliers), 64):
                chunk = f"class{j}_part{i // 64}"
                lines.append(f"def {chunk} : List ℚ := {listing(map(q, multipliers[i:i + 64]))}")
                chunks.append(chunk)
            parts = " ++ ".join(chunks) or "[]"
            name = f"class{j}"
            lines.append(f"def {name} : LPMarginWitness := ⟨{parts}, {q(cls['upper_bound'])}, true⟩")
            classes.append(name)
        lines.append(f"def certificate : LPCertificate := ⟨{input_parts}, {pre_terms}, {listing(classes)}⟩")
        soundness = "lp_certificate_sound"
    else:
        lines.append(f"def certificate : Certificate := ⟨{input_parts}, {pre_terms}⟩")
        soundness = "certificate_sound"
    if split_checks:
        lines.append("set_option Elab.async false")
        for competitor in range(10):
            if competitor != doc["label"]:
                lines.extend([
                    f"private theorem margin{competitor} :",
                    f"    oneHiddenMargin layer0 layer1 certificate.inputBounds pre0 label {competitor} = true := by",
                    "  decide +kernel",
                ])
    lines.extend(["", f"theorem {theorem_name} : RobustAt trainedModel image epsilon label := by"])
    if split_checks:
        lines.extend([
            "  apply one_hidden_certificate_sound layer0 layer1 image epsilon label certificate.inputBounds pre0",
            "  · decide +kernel",
            "  · decide +kernel",
            "  · decide +kernel",
            "  · decide +kernel",
            "  · intro j hj",
            "    fin_cases j",
        ])
        for competitor in range(10):
            step = "(hj rfl).elim" if competitor == doc["label"] else f"margin{competitor}"
            lines.append(f"    · exact {step}")
    else:
        lines.extend([
            f"  apply {soundness} trainedModel image epsilon label certificate",
            "  decide +kernel",
        ])
    lines.extend([
        "",
        f"#print axioms {theorem_name}",
        "",
        f"end CertifiedMNIST.{namespace}",
        "",
    ])
    return namespace, "\n".join(lines)
