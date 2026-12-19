using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::_to_copy")]
internal sealed class CastOperator() : UnaryOperator<Onnxify.Cast>("Cast", "to_type", ["Tensor.to_type"])
{
    public override IReadOnlyList<string> AttributeNames { get; } = ["round_mode", "saturate", "to"];

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (!TryGetTypedNode(node, out var cast))
        {
            return $"Cast requires the generated node type '{nameof(Onnxify.Cast)}'.";
        }

        if (!IsTorchSharpTarget(cast.To))
        {
            return $"ONNX Cast target element type '{cast.To}' is not supported by TorchSharp ScalarType.";
        }

        if (cast.Saturate is not (null or 1))
        {
            return $"ONNX Cast saturate='{cast.Saturate}' is unsupported; only the default saturating behavior is supported.";
        }

        var outputElementType = cast.To switch
        {
            1 => CompilerElementType.Float32,
            2 => CompilerElementType.UInt8,
            3 => CompilerElementType.Int8,
            5 => CompilerElementType.Int16,
            6 => CompilerElementType.Int32,
            7 => CompilerElementType.Int64,
            9 => CompilerElementType.Boolean,
            10 => CompilerElementType.Float16,
            11 => CompilerElementType.Float64,
            16 => CompilerElementType.BFloat16,
            _ => (CompilerElementType?)null,
        };

        return ValidateOutputElementType(node, knownTypes, outputElementType);
    }

    internal override void PrintOnnx(
        OnnxGraph graph,
        CompilerOnnxStep operation,
        long? standardOnnxOpsetVersion
    )
    {
        if (operation.Node is not Onnxify.Cast cast || standardOnnxOpsetVersion is not < 24)
        {
            base.PrintOnnx(graph, operation);
            return;
        }

        // Cast-24 added round_mode. Omit it when emitting to an older standard opset.
        var legacyCast = new Onnxify.Cast(
            cast.Name,
            new CastInputOutputOptions
            {
                Input = cast.Inputs[0],
                Output = cast.Outputs[0],
                To = cast.To,
                Saturate = cast.Saturate,
                RoundMode = null,
            });
        legacyCast.Domain = cast.Domain;
        legacyCast.DocString = cast.DocString;
        graph.AddNode(legacyCast);
    }

    private static bool IsTorchSharpTarget(long typeCode)
    {
        return typeCode is 1 or 2 or 3 or 5 or 6 or 7 or 9 or 10 or 11 or 16;
    }

    private static bool IsInteger(CompilerElementType type)
    {
        return type is CompilerElementType.Int8 or CompilerElementType.Int16 or CompilerElementType.Int32 or CompilerElementType.Int64
            or CompilerElementType.UInt8 or CompilerElementType.UInt16 or CompilerElementType.UInt32 or CompilerElementType.UInt64;
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (expression is not CompilerInvocationExpression invocation || context.Receiver is null || invocation.Arguments.Count != 1
            || !CompilerOperatorRegistry.TryGetMemberPath(invocation.Arguments[0], out var targetType)
            || !TryGetTargetType(targetType, out var code))
        {
            throw context.Unsupported(expression, "Tensor.to_type requires a tensor receiver and a supported constant ScalarType value.");
        }

        var node = new Onnxify.Cast(
            name: OnnxName.ToLowerInvariant(),
            options: new CastInputOutputOptions
            {
                Input = new OnnxEdge(context.RequireTensorReference(context.Receiver, "Tensor.to_type").Name),
                RoundMode = null,
                Saturate = null,
                To = code,
                Output = context.RequireSingleOutputEdge(this),
            });
        context.AddOperation(this, node, expression.Span);
        return true;
    }

    private static bool TryGetTargetType(string path, out long code)
    {
        var name = path.Split('.').Last();
        (code, _) = name switch
        {
            "Float32" => (1L, true),
            "Byte" => (2L, true),
            "Int8" => (3L, true),
            "Int16" => (5L, true),
            "Int32" => (6L, true),
            "Int64" => (7L, true),
            "Bool" => (9L, true),
            "Float16" => (10L, true),
            "Float64" => (11L, true),
            "BFloat16" => (16L, true),
            _ => (0L, false),
        };
        return code != 0;
    }

    public override CompilerElementType? GetTorchSharpOutputElementType(CompilerInvocationExpression invocation)
    {
        if (invocation.Arguments.Count != 1 || !CompilerOperatorRegistry.TryGetMemberPath(invocation.Arguments[0], out var targetType)
            || !TryGetTargetType(targetType, out var code))
        {
            return null;
        }

        return code switch
        {
            1 => CompilerElementType.Float32,
            2 => CompilerElementType.UInt8,
            3 => CompilerElementType.Int8,
            5 => CompilerElementType.Int16,
            6 => CompilerElementType.Int32,
            7 => CompilerElementType.Int64,
            9 => CompilerElementType.Boolean,
            10 => CompilerElementType.Float16,
            11 => CompilerElementType.Float64,
            16 => CompilerElementType.BFloat16,
            _ => null,
        };
    }

    protected override string PrintTorchSharp(Onnxify.Cast node, CompilerSourceSpan? span)
    {
        var typeName = node.To switch
        {
            1 => "Float32",
            2 => "Byte",
            3 => "Int8",
            5 => "Int16",
            6 => "Int32",
            7 => "Int64",
            9 => "Bool",
            10 => "Float16",
            11 => "Float64",
            16 => "BFloat16",
            _ => throw new CSharpCompilerDiagnosticException(
                CompilerDiagnosticCodes.Unsupported,
                $"ONNX Cast target element type '{node.To}' is unsupported.",
                CompilerDiagnosticStage.Emit,
                span),
        };
        return $"{CompilerCSharpNaming.Identifier(node.Inputs[0].Name)}.to_type(torch.ScalarType.{typeName})";
    }

}

