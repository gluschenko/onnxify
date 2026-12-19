using Onnxify;

namespace Onnxify.Compiler.Operators;

internal abstract class BinaryOperator<TNode> : BroadcastOperator<TNode>
    where TNode : OnnxNode
{
    protected BinaryOperator(
        string name,
        string methodName,
        bool supportsBroadcast = false,
        CompilerElementType? outputType = null,
        IReadOnlyList<CompilerElementType?>? inputTypes = null,
        string? binaryToken = null,
        IEnumerable<string>? forms = null)
        : base(CompilerOperatorIdentity.Onnx(name))
    {
        MethodName = methodName;
        OperatorTokenValue = binaryToken ?? string.Empty;
        SupportsMultidirectionalBroadcast = supportsBroadcast;
        OutputElementType = outputType;
        InputElementTypes = inputTypes ?? Array.Empty<CompilerElementType?>();
        var aliases = forms ?? [$"torch.{methodName}", $"Tensor.{methodName}"];
        TorchSharpForms = aliases.Select(CompilerTorchSharpForm.Call)
            .Concat(binaryToken is null ? Array.Empty<CompilerTorchSharpForm>() : [CompilerTorchSharpForm.Binary(binaryToken)])
            .ToArray();
    }

    protected string MethodName { get; }
    public override string? TorchSharpMethod => MethodName;
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; }
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;
    public override bool SupportsMultidirectionalBroadcast { get; }
    public override CompilerElementType? OutputElementType { get; }
    public override IReadOnlyList<CompilerElementType?> InputElementTypes { get; }

    public override string? ValidateOnnxNode(
        OnnxNode node,
        IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateOutputElementType(node, knownTypes, OutputElementType);
    }

    protected override string PrintTorchSharp(TNode node, CompilerSourceSpan? span)
    {
        return $"({CompilerCSharpNaming.Identifier(node.Inputs[0].Name)} {OperatorToken} {CompilerCSharpNaming.Identifier(node.Inputs[1].Name)})";
    }

    protected bool TryScanKnownBooleanInputsAsLogical(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression,
        CompilerOperator logicalOperator,
        bool allowsExplicitDefaultAlpha = false,
        bool allowsAnyNonZeroAlpha = false,
        bool allowsNumericBooleanScalar = false)
    {
        IReadOnlyList<CompilerExpression> operands = expression switch
        {
            CompilerBinaryExpression binary => [binary.Left, binary.Right],
            CompilerInvocationExpression invocation => (context.Receiver is null
                    ? Array.Empty<CompilerExpression>()
                    : [context.Receiver])
                .Concat(invocation.Arguments)
                .ToArray(),
            _ => Array.Empty<CompilerExpression>(),
        };

        if (operands.Count == 3
            && allowsExplicitDefaultAlpha
            && (IsOneScalarLiteral(operands[2])
                || allowsAnyNonZeroAlpha && IsNonZeroScalarLiteral(operands[2])))
        {
            operands = [operands[0], operands[1]];
        }

        if (operands.Count != 2)
        {
            return false;
        }

        // Do not create Boolean scalar initializers until the expression is known
        // to be Boolean. This path is also tried before numeric Add/Sub lowering.
        if (!operands.Any(operand => TryGetKnownBooleanTensorReference(context, operand, out _)))
        {
            return false;
        }

        var references = new List<CompilerValueReference>(2);
        var hasBooleanTensor = false;
        for (var index = 0; index < operands.Count; index++)
        {
            if (TryGetKnownBooleanTensorReference(context, operands[index], out var tensorReference))
            {
                references.Add(tensorReference);
                hasBooleanTensor = true;
                continue;
            }

            if (operands[index] is CompilerLiteralExpression { Literal: CompilerBooleanLiteral }
                && context.TryAddScalarInitializer(
                    logicalOperator,
                    index,
                    operands[index],
                    out var scalarReference,
                    CompilerElementType.Boolean))
            {
                references.Add(scalarReference);
                continue;
            }

            if (allowsNumericBooleanScalar
                && IsNumericScalarLiteral(operands[index])
                && context.TryAddScalarInitializer(
                    logicalOperator,
                    index,
                    operands[index],
                    out scalarReference,
                    CompilerElementType.Boolean))
            {
                references.Add(scalarReference);
                continue;
            }

            return false;
        }

        if (!hasBooleanTensor)
        {
            return false;
        }

        context.AddOperation(logicalOperator, references, span: expression.Span);
        return true;
    }

    protected bool TryScanKnownBooleanInputsAsIdentity(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression,
        CompilerOperator identityOperator)
    {
        IReadOnlyList<CompilerExpression> operands = expression switch
        {
            CompilerBinaryExpression binary => [binary.Left, binary.Right],
            CompilerInvocationExpression invocation => (context.Receiver is null
                    ? Array.Empty<CompilerExpression>()
                    : [context.Receiver])
                .Concat(invocation.Arguments)
                .ToArray(),
            _ => Array.Empty<CompilerExpression>(),
        };

        if (operands.Count != 3
            || !IsZeroScalarLiteral(operands[2])
            || !TryGetKnownBooleanTensorReference(context, operands[0], out var input))
        {
            return false;
        }

        context.AddOperation(identityOperator, [input], span: expression.Span);
        return true;
    }

    protected bool TryScanKnownBooleanOrderedComparison(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression,
        CompilerOperator logicalOperator,
        bool negateLeft)
    {
        IReadOnlyList<CompilerExpression> operands = expression switch
        {
            CompilerBinaryExpression binary => [binary.Left, binary.Right],
            CompilerInvocationExpression invocation => (context.Receiver is null
                    ? Array.Empty<CompilerExpression>()
                    : [context.Receiver])
                .Concat(invocation.Arguments)
                .ToArray(),
            _ => Array.Empty<CompilerExpression>(),
        };

        if (operands.Count != 2)
        {
            return false;
        }

        var references = new CompilerValueReference[2];
        var hasBooleanTensor = false;
        for (var index = 0; index < operands.Count; index++)
        {
            if (TryGetKnownBooleanTensorReference(context, operands[index], out var tensorReference))
            {
                references[index] = tensorReference;
                hasBooleanTensor = true;
                continue;
            }

            if (operands[index] is CompilerLiteralExpression { Literal: CompilerBooleanLiteral }
                && context.TryAddScalarInitializer(
                    logicalOperator,
                    index,
                    operands[index],
                    out var scalarReference,
                    CompilerElementType.Boolean))
            {
                references[index] = scalarReference;
                continue;
            }

            return false;
        }

        if (!hasBooleanTensor)
        {
            return false;
        }

        var negatedInput = references[negateLeft ? 0 : 1];
        var notOperator = new NotOperator();
        var span = expression.Span;
        var notName = $"__{OnnxName.ToLowerInvariant()}_not_{span?.Start ?? 0}";
        var notOutput = $"{notName}_output";
        context.Builder.AddIntermediateValue(new CompilerValue(
            notOutput,
            new CompilerTensorType(CompilerElementType.Boolean, dimensions: null),
            span));
        context.Builder.AddOperation(notOperator.CreateNode(
            notName,
            [negatedInput],
            [new CompilerValueReference(notOutput)],
            span: span));

        var nonNegatedInput = references[negateLeft ? 1 : 0];
        context.AddOperation(
            logicalOperator,
            [nonNegatedInput, new CompilerValueReference(notOutput)],
            span: span);
        return true;
    }

    private static bool TryGetKnownBooleanTensorReference(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression,
        out CompilerValueReference reference)
    {
        if (expression is CompilerReferenceExpression tensorReference
            && context.Inputs.Any(input => string.Equals(input.Name, tensorReference.Name, StringComparison.Ordinal)
                && input.Type is CompilerTensorType { ElementType: CompilerElementType.Boolean }))
        {
            reference = new CompilerValueReference(tensorReference.Name);
            return true;
        }

        reference = new CompilerValueReference(string.Empty, isEmptyOptional: true);
        return false;
    }

    private string OperatorTokenValue { get; }
    protected virtual string OperatorToken => OperatorTokenValue;
    protected virtual bool AllowsExplicitDefaultAlpha => false;
    protected virtual bool AllowsExplicitNullOptionalArgument => false;

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        IReadOnlyList<CompilerExpression> operands = expression switch
        {
            CompilerBinaryExpression binary => [binary.Left, binary.Right],
            CompilerInvocationExpression invocation => (context.Receiver is null
                    ? Array.Empty<CompilerExpression>()
                    : [context.Receiver])
                .Concat(invocation.Arguments)
                .ToArray(),
            _ => Array.Empty<CompilerExpression>(),
        };
        if ((AllowsExplicitDefaultAlpha || AllowsExplicitNullOptionalArgument) && operands.Count == 3)
        {
            var hasDefaultValue = AllowsExplicitDefaultAlpha && IsOneScalarLiteral(operands[2]);
            var hasExplicitNull = AllowsExplicitNullOptionalArgument
                && operands[2] is CompilerLiteralExpression { Literal: CompilerNullLiteral };
            if (!hasDefaultValue && !hasExplicitNull)
            {
                throw context.Unsupported(
                    expression,
                    $"TorchSharp '{OnnxName}' supports only its default value for this optional argument.");
            }

            operands = [operands[0], operands[1]];
        }

        if (operands.Count != 2)
        {
            throw context.Unsupported(expression, $"TorchSharp operator '{OnnxName}' requires exactly two operands.");
        }

        var references = new List<CompilerValueReference>(2);
        for (var index = 0; index < operands.Count; index++)
        {
            if (operands[index] is CompilerReferenceExpression reference
                && context.Inputs.Any(input => string.Equals(input.Name, reference.Name, StringComparison.Ordinal)
                    && input.Type is CompilerTensorType))
            {
                references.Add(new CompilerValueReference(reference.Name));
                continue;
            }

            if (context.TryAddScalarInitializer(this, index, operands[index], out var scalar))
            {
                references.Add(scalar);
                continue;
            }

            throw context.Unsupported(
                operands[index],
                $"TorchSharp operator '{OnnxName}' requires tensor inputs or a scalar literal paired with a tensor input.");
        }

        context.AddOperation(this, references, span: expression.Span);
        return true;
    }

    private static bool IsOneScalarLiteral(CompilerExpression expression) => expression is CompilerLiteralExpression
    {
        Literal: CompilerFloatingPointLiteral { Value: 1d }
            or CompilerSignedIntegerLiteral { Value: 1 }
            or CompilerUnsignedIntegerLiteral { Value: 1 },
    };

    private static bool IsZeroScalarLiteral(CompilerExpression expression) => expression is CompilerLiteralExpression
    {
        Literal: CompilerFloatingPointLiteral { Value: 0d }
            or CompilerSignedIntegerLiteral { Value: 0 }
            or CompilerUnsignedIntegerLiteral { Value: 0 }
            or CompilerBooleanLiteral { Value: false },
    };

    private static bool IsNonZeroScalarLiteral(CompilerExpression expression) => expression is CompilerLiteralExpression
    {
        Literal: CompilerFloatingPointLiteral { Value: not 0d }
            or CompilerSignedIntegerLiteral { Value: not 0 }
            or CompilerUnsignedIntegerLiteral { Value: not 0 }
            or CompilerBooleanLiteral { Value: true },
    };

    private static bool IsNumericScalarLiteral(CompilerExpression expression) => expression is CompilerLiteralExpression
    {
        Literal: CompilerFloatingPointLiteral or CompilerSignedIntegerLiteral or CompilerUnsignedIntegerLiteral,
    };
}

