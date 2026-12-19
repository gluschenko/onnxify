using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::clamp")]
[CompilerTorchOperator("aten::clamp.Tensor")]
[CompilerTorchOperator("aten::clamp_min")]
[CompilerTorchOperator("aten::clamp_min.Tensor")]
[CompilerTorchOperator("aten::clamp_max")]
[CompilerTorchOperator("aten::clamp_max.Tensor")]
[CompilerTorchOperator("aten::hardtanh")]
internal sealed class ClipOperator() : CompilerOperator<Onnxify.Clip>(CompilerOperatorIdentity.Onnx("Clip"))
{
    private static readonly IReadOnlyCollection<CompilerElementType> SUPPORTED_CLIP_TYPES =
    [
        CompilerElementType.Float16,
        CompilerElementType.Float32,
        CompilerElementType.Float64,
        CompilerElementType.Int8,
        CompilerElementType.Int32,
        CompilerElementType.Int64,
    ];

    public override CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;
    public override bool RejectsNamedTorchSharpArguments(string callName)
    {
        return callName is "torch.clamp" or "Tensor.clamp";
    }
    public override int MinimumInputCount => 1;
    public override int MaximumInputCount => 3;
    protected override bool AllowsEmptyOptionalInputs => true;
    public override IReadOnlyList<string> AttributeNames { get; } = ["min", "max"];
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
    [
        CompilerTorchSharpForm.Call("torch.clamp"),
        CompilerTorchSharpForm.Call("Tensor.clamp"),
        CompilerTorchSharpForm.Call("torch.clamp_min"),
        CompilerTorchSharpForm.Call("Tensor.clamp_min"),
        CompilerTorchSharpForm.Call("torch.clamp_max"),
        CompilerTorchSharpForm.Call("Tensor.clamp_max"),
        CompilerTorchSharpForm.Call("torch.nn.functional.hardtanh"),
    ];

    public override CompilerOnnxStep ScanOnnx(OnnxNode node, string name, CompilerSourceSpan? span)
    {
        if (IsLegacyAttributeFormClip(node))
        {
            // Clip-11 moved the bounds from attributes to inputs. Keep the legacy form raw so
            // validation and TorchSharp printing see the original bounds instead of a lossy projection.
            return new CompilerOnnxStep(node, Descriptor, span, name);
        }

        return base.ScanOnnx(node, name, span);
    }

    internal override OnnxNode GetNodeForAnalysis(OnnxNode node)
    {
        return IsLegacyAttributeFormClip(node) ? node : base.GetNodeForAnalysis(node);
    }

    internal override CompilerOnnxStep PrepareOperationForTorchSharp(CompilerOnnxStep operation)
    {
        return IsLegacyAttributeFormClip(operation.Node)
            ? operation
            : base.PrepareOperationForTorchSharp(operation);
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (expression is not CompilerInvocationExpression invocation)
        {
            return false;
        }

        var operands = (context.Receiver is null
                ? Array.Empty<CompilerExpression>()
                : [context.Receiver])
            .Concat(invocation.Arguments)
            .ToArray();
        var clampMinimum = context.CallName is "torch.clamp_min" or "Tensor.clamp_min";
        var clampMaximum = context.CallName is "torch.clamp_max" or "Tensor.clamp_max";
        var hardTanh = context.CallName is "torch.nn.functional.hardtanh";
        if (hardTanh && (operands.Length is < 1 or > 3))
        {
            throw context.Unsupported(expression, "TorchSharp hardtanh requires an input and optional minimum and maximum scalar bounds.");
        }
        if ((clampMinimum || clampMaximum) && operands.Length != 2)
        {
            throw context.Unsupported(expression, "TorchSharp clamp_min and clamp_max require an input and exactly one bound.");
        }

        if (!clampMinimum && !clampMaximum && !hardTanh && operands.Length != 3)
        {
            throw context.Unsupported(
                expression,
                "TorchSharp clamp requires an input, a minimum, and a maximum; use null for an omitted bound.");
        }

        var input = context.RequireTensorReference(operands[0], OnnxName);
        var inputElementType = context.Inputs
            .First(value => string.Equals(value.Name, input.Name, StringComparison.Ordinal))
            .Type is CompilerTensorType inputTensorType
                ? inputTensorType.ElementType
                : CompilerElementType.Float32;
        CompilerExpression? minimumExpression = null;
        CompilerExpression? maximumExpression = null;
        if (hardTanh)
        {
            minimumExpression = operands.Length >= 2 ? operands[1] : null;
            maximumExpression = operands.Length >= 3 ? operands[2] : null;
        }
        else if (clampMinimum)
        {
            minimumExpression = operands[1];
        }
        else if (clampMaximum)
        {
            maximumExpression = operands[1];
        }
        else
        {
            minimumExpression = operands[1];
            maximumExpression = operands[2];
        }

        var minimumTensor = TryGetTensorReference(minimumExpression);
        var maximumTensor = TryGetTensorReference(maximumExpression);
        if (minimumTensor is not null || maximumTensor is not null)
        {
            if ((minimumExpression is not null && minimumTensor is null && !IsNull(minimumExpression))
                || (maximumExpression is not null && maximumTensor is null && !IsNull(maximumExpression)))
            {
                throw context.Unsupported(expression, "Tensor clamp overloads require tensor bounds or null; scalar clamp overloads require scalar bounds.");
            }

            AddTensorClampOperations(input, minimumTensor, maximumTensor);
            return true;
        }

        var minimum = hardTanh
            ? minimumExpression is null ? AddDefaultBound(-1f, "min") : AddBound(minimumExpression, "min")
            : clampMinimum ? AddBound(operands[1], "min") : clampMaximum ? null : AddBound(operands[1], "min");
        var maximum = hardTanh
            ? maximumExpression is null ? AddDefaultBound(1f, "max") : AddBound(maximumExpression, "max")
            : clampMaximum ? AddBound(operands[1], "max") : clampMinimum ? null : AddBound(operands[2], "max");
        var node = new Onnxify.Clip(
            OnnxName.ToLowerInvariant(),
            new Onnxify.ClipInputOutputOptions
            {
                Input = new OnnxEdge(input.Name),
                Min = minimum,
                Max = maximum,
                Output = context.RequireSingleOutputEdge(this),
            });
        context.AddOperation(this, node, expression.Span);
        return true;

        CompilerValueReference? TryGetTensorReference(CompilerExpression? bound)
        {
            if (bound is CompilerReferenceExpression reference
                && context.Inputs.Any(input => string.Equals(input.Name, reference.Name, StringComparison.Ordinal)
                    && input.Type is CompilerTensorType))
            {
                return new CompilerValueReference(reference.Name);
            }

            return null;
        }

        bool IsNull(CompilerExpression bound) => bound is CompilerLiteralExpression { Literal: CompilerNullLiteral };

        void AddTensorClampOperations(
            CompilerValueReference inputReference,
            CompilerValueReference? minReference,
            CompilerValueReference? maxReference)
        {
            var inputType = context.Inputs
                .First(input => string.Equals(input.Name, inputReference.Name, StringComparison.Ordinal))
                .Type;
            var current = inputReference;

            if (minReference is not null)
            {
                current = AddOperation(
                    new MaxOperator(),
                    "min",
                    current,
                    minReference,
                    maxReference is null ? context.Outputs[0].Name : $"{context.Outputs[0].Name}__after_min",
                    inputType);
            }

            if (maxReference is not null)
            {
                AddOperation(
                    new MinOperator(),
                    "max",
                    current,
                    maxReference,
                    context.Outputs[0].Name,
                    inputType);
            }
        }

        CompilerValueReference AddOperation(
            CompilerOperator compilerOperator,
            string suffix,
            CompilerValueReference left,
            CompilerValueReference right,
            string outputName,
            CompilerType outputType)
        {
            if (!context.Builder.HasOutput(outputName))
            {
                context.Builder.AddIntermediateValue(new CompilerValue(outputName, outputType, expression.Span));
            }

            context.Builder.AddOperation(compilerOperator.CreateNode(
                $"{outputName}__{suffix}",
                [left, right],
                [new CompilerValueReference(outputName)],
                span: expression.Span));
            return new CompilerValueReference(outputName);
        }

        OnnxEdge? AddBound(CompilerExpression bound, string label)
        {
            if (bound is CompilerLiteralExpression { Literal: CompilerNullLiteral })
            {
                return null;
            }

            if (bound is CompilerInvocationExpression
                {
                    Target: CompilerMemberAccessExpression
                    {
                        Target: CompilerReferenceExpression reference,
                        MemberName: "item",
                    },
                    Arguments.Count: 0,
                })
            {
                return new OnnxEdge(context.RequireTensorReference(reference, OnnxName).Name);
            }

            var value = ReadNumericLiteral(bound);
            var name = $"__clip_{label}_{context.Outputs[0].Name}";
            var type = new CompilerTensorType(inputElementType, Array.Empty<CompilerDimension>());
            context.Builder.AddStateMember(
                new CompilerStateMember(
                    name,
                    CompilerStateMemberKind.Initializer,
                    type,
                    new CompilerTensorLiteral(
                        inputElementType,
                        Array.Empty<CompilerDimension>(),
                        [CreateBoundLiteral(value)])));
            return new OnnxEdge(name);
        }

        OnnxEdge AddDefaultBound(float value, string label)
        {
            var name = $"__clip_{label}_{context.Outputs[0].Name}";
            var type = new CompilerTensorType(inputElementType, Array.Empty<CompilerDimension>());
            context.Builder.AddStateMember(
                new CompilerStateMember(
                    name,
                    CompilerStateMemberKind.Initializer,
                    type,
                    new CompilerTensorLiteral(
                        inputElementType,
                        Array.Empty<CompilerDimension>(),
                        [CreateBoundLiteral(value)])));
            return new OnnxEdge(name);
        }

        double ReadNumericLiteral(CompilerExpression bound)
        {
            if (bound is CompilerUnaryExpression
                {
                    Operator: "-",
                    Expression: CompilerLiteralExpression { Literal: CompilerFloatingPointLiteral negative },
                })
            {
                return -negative.Value;
            }

            if (bound is CompilerUnaryExpression
                {
                    Operator: "-",
                    Expression: CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral negativeInteger },
                })
            {
                return -negativeInteger.Value;
            }

            if (bound is CompilerLiteralExpression { Literal: CompilerFloatingPointLiteral floatingPoint })
            {
                return floatingPoint.Value;
            }

            if (bound is CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral integer })
            {
                return integer.Value;
            }

            if (bound is CompilerLiteralExpression { Literal: CompilerUnsignedIntegerLiteral unsignedInteger })
            {
                return unsignedInteger.Value;
            }

            throw context.Unsupported(bound, "TorchSharp clamp bounds must be compile-time numeric scalar values or null.");
        }

        CompilerScalarLiteral CreateBoundLiteral(double value)
        {
            try
            {
                return inputElementType switch
                {
                    CompilerElementType.Float16 or CompilerElementType.Float32 or CompilerElementType.Float64 =>
                        new CompilerFloatingPointLiteral(inputElementType, value),
                    CompilerElementType.Int8 => new CompilerSignedIntegerLiteral(inputElementType, checked((sbyte)Math.Truncate(value))),
                    CompilerElementType.Int32 => new CompilerSignedIntegerLiteral(inputElementType, checked((int)Math.Truncate(value))),
                    CompilerElementType.Int64 => new CompilerSignedIntegerLiteral(inputElementType, checked((long)Math.Truncate(value))),
                    _ => throw context.Unsupported(expression, $"TorchSharp clamp does not support '{inputElementType}' bounds."),
                };
            }
            catch (OverflowException)
            {
                throw context.Unsupported(expression, $"TorchSharp clamp bound is outside the range of '{inputElementType}'.");
            }
        }
    }

    protected override string PrintTorchSharp(Onnxify.Clip node, CompilerSourceSpan? span)
    {
        var min = node.Min is null
            ? "null"
            : $"{CompilerCSharpNaming.Identifier(node.Min.Name)}.item<float>()";
        var max = node.Max is null
            ? "null"
            : $"{CompilerCSharpNaming.Identifier(node.Max.Name)}.item<float>()";
        return $"{CompilerCSharpNaming.Identifier(node.Input.Name)}.clamp({min}, {max})";
    }

    protected override string PrintTorchSharp(
        Onnxify.Clip node,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        if (IsLegacyAttributeFormClip(operation.Node))
        {
            return PrintLegacyClip(operation);
        }

        var input = CompilerCSharpNaming.Identifier(node.Input.Name);
        var min = PrintBound(node.Min);
        var max = PrintBound(node.Max);
        var result = $"{input}.clamp({min}, {max})";

        return result;

        string PrintBound(IOnnxGraphEdge? bound)
        {
            if (bound is null)
            {
                return "null";
            }

            if (context.TryGetTensorInitializer(bound.Name, out var initializer)
                && initializer is { Dimensions.Count: 0, Values.Count: 1 }
                && TryFormatScalar(initializer.Values[0], out var scalar))
            {
                return scalar;
            }

            var scalarType = context.TryGetValueType(bound.Name, out var boundType)
                && boundType is CompilerTensorType tensorType
                    ? CSharpScalarType(tensorType.ElementType)
                    : "float";
            var result = $"{CompilerCSharpNaming.Identifier(bound.Name)}.item<{scalarType}>()";

            return result;
        }
    }

    protected override string PrintTorchSharpCompatibility(
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        if (!IsLegacyAttributeFormClip(operation.Node))
        {
            throw Unsupported(operation.Span, $"Clip requires generated node type '{nameof(Onnxify.Clip)}'.");
        }

        var result = PrintLegacyClip(operation);

        return result;
    }

    private static string PrintLegacyClip(CompilerOnnxStep operation)
    {
        var originalNode = operation.Node;
        var legacyMinimum = originalNode.Attributes
            .FirstOrDefault(static attribute => attribute.Name == "min")
            ?.GetValue();
        var legacyMaximum = originalNode.Attributes
            .FirstOrDefault(static attribute => attribute.Name == "max")
            ?.GetValue();
        var input = CompilerCSharpNaming.Identifier(originalNode.Inputs[0].Name);
        var minimum = PrintLegacyBound(legacyMinimum);
        var maximum = PrintLegacyBound(legacyMaximum);
        var result = $"{input}.clamp({minimum}, {maximum})";

        return result;
    }

    public override string? ValidateOnnxNode(
        OnnxNode node,
        IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (IsLegacyAttributeFormClip(node)
            && node.Inputs.Count == 1
            && node.Outputs.Count == 1
            && node.Attributes.All(static attribute => attribute.GetValue() is float))
        {
            var inputTypeError = ValidateKnownInputElementTypes(
                node,
                knownTypes,
                SUPPORTED_CLIP_TYPES,
                "Compiler Clip does not support this input element type in the ONNX Runtime CPU and TorchLib intersection.");
            return inputTypeError ?? ValidateOutputElementType(node, knownTypes);
        }

        if (!TryGetTypedNode(node, out var clip))
        {
            return $"Clip requires the generated node type '{nameof(Onnxify.Clip)}'.";
        }

        if (clip.Input is null)
        {
            return "ONNX Clip requires its input tensor.";
        }

        CompilerElementType? inputElementType = knownTypes.TryGetValue(clip.Input.Name, out var inputType)
            && inputType is CompilerTensorType inputTensor
                ? inputTensor.ElementType
                : null;

        if (inputElementType is { } knownInputElementType && !SUPPORTED_CLIP_TYPES.Contains(knownInputElementType))
        {
            return $"Compiler Clip does not support input element type '{knownInputElementType}' in the ONNX Runtime CPU and TorchLib intersection.";
        }

        if (inputElementType is { } knownOutputComparisonInputType
            && knownTypes.TryGetValue(clip.Output.Name, out var outputType))
        {
            if (outputType is not CompilerTensorType outputTensorType)
            {
                return "Compiler Clip requires a tensor output.";
            }

            if (knownOutputComparisonInputType != outputTensorType.ElementType)
            {
                return $"Compiler Clip output element type '{outputTensorType.ElementType}' must match input element type '{knownOutputComparisonInputType}'.";
            }
        }

        CompilerElementType? firstBoundElementType = null;

        foreach (var bound in new[] { clip.Min, clip.Max })
        {
            if (bound is null || !knownTypes.TryGetValue(bound.Name, out var type))
            {
                continue;
            }

            if (type is not CompilerTensorType tensorType
                || tensorType.Dimensions is null
                || tensorType.Dimensions.Any(static dimension => dimension is not CompilerFixedDimension { Value: 1 }))
            {
                return "Compiler Clip supports scalar or statically known single-element min and max inputs only.";
            }

            if (!SUPPORTED_CLIP_TYPES.Contains(tensorType.ElementType))
            {
                return $"Compiler Clip does not support bound element type '{tensorType.ElementType}' in the ONNX Runtime CPU and TorchLib intersection.";
            }

            if (inputElementType is { } knownInputType && knownInputType != tensorType.ElementType)
            {
                return $"Compiler Clip bound element type '{tensorType.ElementType}' must match input element type '{knownInputType}'.";
            }

            if (firstBoundElementType is { } firstType && firstType != tensorType.ElementType)
            {
                return $"Compiler Clip min and max element types must match; found '{firstType}' and '{tensorType.ElementType}'.";
            }

            firstBoundElementType ??= tensorType.ElementType;
        }

        return null;
    }

    private static bool IsLegacyAttributeFormClip(OnnxNode node)
    {
        return node.GetType() == typeof(OnnxNode)
            && node.OpType == "Clip"
            && node.Inputs.Count == 1
            && node.Attributes.Count > 0
            && node.Attributes.All(static attribute => attribute.Name is "min" or "max");
    }

    private static string PrintLegacyBound(object? value)
    {
        if (value is null)
        {
            return "null";
        }

        var bound = (float)value;
        if (float.IsNaN(bound))
        {
            return "float.NaN";
        }

        if (float.IsPositiveInfinity(bound))
        {
            return "float.PositiveInfinity";
        }

        if (float.IsNegativeInfinity(bound))
        {
            return "float.NegativeInfinity";
        }

        return bound.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "f";
    }

    private static bool TryFormatScalar(CompilerLiteral literal, out string formatted)
    {
        formatted = literal switch
        {
            CompilerFloatingPointLiteral value when value.ElementType == CompilerElementType.Float64 =>
                value.Value.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "d",
            CompilerFloatingPointLiteral value => Float((float)value.Value),
            CompilerSignedIntegerLiteral value when value.ElementType == CompilerElementType.Int64 =>
                value.Value.ToString(System.Globalization.CultureInfo.InvariantCulture) + "L",
            CompilerSignedIntegerLiteral value => value.Value.ToString(System.Globalization.CultureInfo.InvariantCulture),
            CompilerUnsignedIntegerLiteral value when value.ElementType == CompilerElementType.UInt64 =>
                value.Value.ToString(System.Globalization.CultureInfo.InvariantCulture) + "UL",
            CompilerUnsignedIntegerLiteral value => value.Value.ToString(System.Globalization.CultureInfo.InvariantCulture) + "U",
            _ => string.Empty,
        };
        return formatted.Length > 0;
    }

    private static string CSharpScalarType(CompilerElementType elementType) => elementType switch
    {
        CompilerElementType.Float16 => "Half",
        CompilerElementType.Float32 => "float",
        CompilerElementType.Float64 => "double",
        CompilerElementType.Int8 => "sbyte",
        CompilerElementType.Int32 => "int",
        CompilerElementType.Int64 => "long",
        _ => "float",
    };
}
