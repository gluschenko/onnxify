using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Onnxify;
using Onnxify.Compiler.Helpers;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

internal sealed class LstmOperator : CompilerOperator<Onnxify.LSTM>
{
    private static readonly string[] _attributes =
    ["activation_alpha", "activation_beta", "activations", "clip", "direction", "hidden_size", "input_forget", "layout"];

    public LstmOperator() : base(CompilerOperatorIdentity.Onnx("LSTM")) { }

    // This is the compiler's canonical functional form. It deliberately describes ONNX LSTM
    // tensors directly, rather than routing the operator through Deep Export's module exporter.
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
        [CompilerTorchSharpForm.Call("torch.nn.functional.lstm"), CompilerTorchSharpForm.Call("torch.nn.functional.lstm_batch_first")];
    public override CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;
    public override int MinimumInputCount => 3;
    public override int MaximumInputCount => 8;
    public override int MinimumOutputCount => 1;
    public override int MaximumOutputCount => 3;
    public override IReadOnlyList<string> AttributeNames => _attributes;
    protected override bool AllowsEmptyOptionalInputs => true;
    protected override bool AllowsEmptyOptionalOutputs => true;

    public override bool TryRewriteTorchSharpModuleCall(
        CompilerTorchSharpChildModuleDescriptor childModule,
        string childName,
        InvocationExpressionSyntax invocation,
        out ExpressionSyntax? rewrittenExpression)
    {
        if (!childModule.TypeName.EndsWith(".LSTM", StringComparison.Ordinal)
            || childModule.Module is null
            || invocation.ArgumentList.Arguments.Count < 1
            || !TryGetIntegerSetting(childModule.Module, "_hidden_size", out var hiddenSize)
            || !TryGetIntegerSetting(childModule.Module, "_num_layers", out var layerCount)
            || layerCount != 1
            || !TryGetBooleanSetting(childModule.Module, "_bidirectional", out var bidirectional)
            || !TryGetBooleanSetting(childModule.Module, "_batch_first", out var batchFirst))
        {
            rewrittenExpression = null;
            return false;
        }

        var arguments = new List<ArgumentSyntax>
        {
            invocation.ArgumentList.Arguments[0],
            SyntaxFactory.Argument(SyntaxFactory.ParseExpression($"{childName}.__oxy_W")),
            SyntaxFactory.Argument(SyntaxFactory.ParseExpression($"{childName}.__oxy_R")),
            SyntaxFactory.Argument(SyntaxFactory.ParseExpression($"{childName}.__oxy_B")),
            SyntaxFactory.Argument(SyntaxFactory.LiteralExpression(
                SyntaxKind.NumericLiteralExpression,
                SyntaxFactory.Literal(hiddenSize))),
            SyntaxFactory.Argument(SyntaxFactory.LiteralExpression(
                SyntaxKind.StringLiteralExpression,
                SyntaxFactory.Literal(bidirectional ? "bidirectional" : "forward"))),
            SyntaxFactory.Argument(SyntaxFactory.LiteralExpression(
                SyntaxKind.NumericLiteralExpression,
                SyntaxFactory.Literal(0))),
        };
        var target = batchFirst
            ? "torch.nn.functional.lstm_batch_first"
            : "torch.nn.functional.lstm";
        rewrittenExpression = SyntaxFactory.InvocationExpression(
            SyntaxFactory.ParseExpression(target),
            SyntaxFactory.ArgumentList(SyntaxFactory.SeparatedList(arguments)));
        return true;
    }

    public override IReadOnlyCollection<string> PrintTorchSharpHelpers()
    {
        return
        [
            CompilerRecurrentDirection.PrintTorchSharpHelper(),
            PrintOnnxLstmHelper(),
        ];
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (context.CallName == "torch.nn.functional.lstm_batch_first")
        {
            throw context.Unsupported(expression,
                "The batch-first LSTM module form is lowered through runtime C# control flow and cannot be scanned as a standalone ONNX LSTM call.");
        }

        if (context.CallName != "torch.nn.functional.lstm"
            || context.Receiver is not null
            || context.Invocation is not { Arguments.Count: >= 4 and <= 7 } invocation)
        {
            return false;
        }

        var arguments = invocation.Arguments;
        var inputs = new List<CompilerValueReference>
        {
            context.RequireTensorReference(arguments[0], OnnxName),
            context.RequireTensorReference(arguments[1], OnnxName),
            context.RequireTensorReference(arguments[2], OnnxName),
        };
        inputs.Add(arguments[3] is CompilerLiteralExpression { Literal: CompilerNullLiteral }
            ? new CompilerValueReference(string.Empty, isEmptyOptional: true)
            : context.RequireTensorReference(arguments[3], OnnxName));

        var hiddenSize = arguments.Count > 4
            ? StaticInt64Vector.ReadScalar(arguments[4], context, "LSTM hidden_size")
            : GetHiddenSizeFromWeight(arguments[2], context);
        if (hiddenSize <= 0)
        {
            throw context.Unsupported(expression, "LSTM hidden_size must be a positive compile-time integer.");
        }

        var direction = arguments.Count > 5 ? ReadString(arguments[5], context, "LSTM direction") : "forward";
        if (!CompilerRecurrentDirection.IsSupported(direction))
        {
            throw context.Unsupported(arguments.Count > 5 ? arguments[5] : expression,
                "LSTM direction must be 'forward', 'reverse', or 'bidirectional'.");
        }

        var inputForget = arguments.Count > 6 && StaticInt64Vector.ReadScalar(arguments[6], context, "LSTM input_forget") != 0;
        context.AddOperation(this, inputs,
        [
            new CompilerAttribute("hidden_size", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, hiddenSize)),
            new CompilerAttribute("direction", new CompilerStringLiteral(direction)),
            new CompilerAttribute("input_forget", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, inputForget ? 1 : 0)),
        ], expression.Span);
        return true;
    }

    private static string ReadString(CompilerExpression expression, TorchSharpOperatorScanContext context, string name)
    {
        return expression is CompilerLiteralExpression { Literal: CompilerStringLiteral value }
            ? value.Value
            : throw context.Unsupported(expression, $"{name} must be a compile-time string literal.");
    }

    private static long GetHiddenSizeFromWeight(CompilerExpression expression, TorchSharpOperatorScanContext context)
    {
        if (expression is CompilerReferenceExpression reference)
        {
            var type = context.Inputs.FirstOrDefault(input => input.Name == reference.Name)?.Type as CompilerTensorType;
            if (type?.Dimensions?.LastOrDefault() is CompilerFixedDimension dimension)
            {
                return dimension.Value;
            }
        }

        throw context.Unsupported(expression, "LSTM hidden_size must be supplied explicitly when it cannot be inferred from recurrent weight metadata.");
    }

    protected override string PrintTorchSharp(Onnxify.LSTM node, CompilerSourceSpan? span)
    {
        var inputs = node.Inputs.Select(static edge => string.IsNullOrEmpty(edge.Name)
            ? "null"
            : CompilerCSharpNaming.Identifier(edge.Name)).ToArray();
        var hiddenSize = AttributeValue<long>(node, "hidden_size", 1L);
        var direction = AttributeValue<string>(node, "direction", "forward");
        var inputForget = AttributeValue<long>(node, "input_forget", 0L);
        var layout = AttributeValue<long>(node, "layout", 0L);
        var clip = AttributeValue<float?>(node, "clip", null);
        if (hiddenSize <= 0 || !CompilerRecurrentDirection.IsSupported(direction)
            || layout != 0 || clip is not null
            || AttributeValue<string[]>(node, "activations", []).Length != 0
            || AttributeValue<float[]>(node, "activation_alpha", []).Length != 0
            || AttributeValue<float[]>(node, "activation_beta", []).Length != 0
            || inputs.Length > 4 && inputs.Skip(4).Any(static input => input != "null"))
        {
            throw Unsupported(span, "TorchSharp LSTM lowering currently supports layout=0, default activations, no clipping, and omitted sequence/state/peephole inputs.");
        }

        var bias = inputs.Length > 3 ? inputs[3] : "null";
        var expression = CompilerTorchSharpCall.Format(
            methodName: "RunOnnxLstm",
            arguments:
            [
                $"input: {inputs[0]}",
                $"weights: {inputs[1]}",
                $"recurrentWeights: {inputs[2]}",
                $"bias: {bias}",
                $"hiddenSize: {hiddenSize}L",
                $"direction: \"{direction}\"",
                $"inputForget: {inputForget}L",
            ]
        );
        var result = node.Outputs.Count == 1 ? expression + "[0]" : expression;

        return result;
    }

    protected override string PrintTorchSharp(
        Onnxify.LSTM node,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        var expression = PrintTorchSharp(node, operation.Span);
        var result = node.Outputs.Count > 1
            && node.Outputs.Skip(1).All(output => !context.IsValueUsed(output.Name))
                ? expression + "[0]"
                : expression;

        return result;
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var direction = AttributeValue<string>(node, "direction", "forward");
        if (!CompilerRecurrentDirection.IsSupported(direction))
        {
            return $"ONNX LSTM direction '{direction}' is not supported.";
        }

        var layout = AttributeValue<long>(node, "layout", 0L);
        if (layout != 0)
        {
            return "ONNX LSTM layout=1 is not supported by the current TorchSharp lowering.";
        }

        if (AttributeValue<string[]>(node, "activations", []).Length != 0
            || AttributeValue<float[]>(node, "activation_alpha", []).Length != 0
            || AttributeValue<float[]>(node, "activation_beta", []).Length != 0
            || AttributeValue<float?>(node, "clip", null) is not null
            || node.Inputs.Skip(4).Any(static input => !string.IsNullOrEmpty(input.Name)))
        {
            return "ONNX LSTM lowering currently supports default activations without clipping and omitted sequence/state/peephole inputs.";
        }

        return null;
    }

    private static T AttributeValue<T>(OnnxNode node, string name, T defaultValue)
    {
        var attribute = node.Attributes.FirstOrDefault(attribute => string.Equals(attribute.Name, name, StringComparison.Ordinal));
        if (attribute is null) return defaultValue;
        var value = attribute.GetValue();
        return value is T typed ? typed : defaultValue;
    }

    private static bool TryGetIntegerSetting(CompilerTorchSharpModuleDescriptor descriptor, string name, out int value)
    {
        var setting = descriptor.StateMembers.FirstOrDefault(member => string.Equals(member.Name, name, StringComparison.Ordinal));
        if (setting?.Value is CompilerSignedIntegerLiteral integer)
        {
            value = checked((int)integer.Value);
            return true;
        }

        value = 0;
        return false;
    }

    private static bool TryGetBooleanSetting(CompilerTorchSharpModuleDescriptor descriptor, string name, out bool value)
    {
        var setting = descriptor.StateMembers.FirstOrDefault(member => string.Equals(member.Name, name, StringComparison.Ordinal));
        if (setting?.Value is CompilerBooleanLiteral boolean)
        {
            value = boolean.Value;
            return true;
        }

        value = false;
        return false;
    }

    private static string PrintOnnxLstmHelper()
    {
        var builder = new CompilerCSharpCodeBuilder();
        builder.Line("private static global::TorchSharp.torch.Tensor[] RunOnnxLstm(");
        builder.Indent++;
        builder.Line("global::TorchSharp.torch.Tensor input,");
        builder.Line("global::TorchSharp.torch.Tensor weights,");
        builder.Line("global::TorchSharp.torch.Tensor recurrentWeights,");
        builder.Line("global::TorchSharp.torch.Tensor bias,");
        builder.Line("long hiddenSize,");
        builder.Line("string direction,");
        builder.Line("long inputForget");
        builder.Indent--;
        builder.Line(")");
        builder.Line("{");
        builder.Indent++;
        builder.Line("var directionCount = GetOnnxDirectionCount(direction);");
        builder.Line("var sequenceLength = input.shape[0];");
        builder.Line("var batchSize = input.shape[1];");
        builder.Line("var outputsByDirection = new global::TorchSharp.torch.Tensor[directionCount][];");
        builder.Line("var finalHidden = new global::TorchSharp.torch.Tensor[directionCount];");
        builder.Line("var finalCell = new global::TorchSharp.torch.Tensor[directionCount];");
        builder.Line("for (var directionIndex = 0; directionIndex < directionCount; directionIndex++)");
        builder.Line("{");
        builder.Indent++;
        builder.Line("var reverse = IsOnnxDirectionReversed(direction, directionIndex);");
        builder.Line("var inputWeights = weights.select(0, directionIndex);");
        builder.Line("var recurrent = recurrentWeights.select(0, directionIndex);");
        builder.Line("var directionBias = bias is null");
        builder.Indent++;
        builder.Line("? torch.zeros(");
        builder.Indent++;
        builder.Line("new long[] { directionCount, 8 * hiddenSize },");
        builder.Line("dtype: input.dtype,");
        builder.Line("device: input.device");
        builder.Indent--;
        builder.Line(").select(0, directionIndex)");
        builder.Line(": bias.select(0, directionIndex);");
        builder.Indent--;
        builder.Line("var inputBias = directionBias.narrow(0, 0, 4 * hiddenSize);");
        builder.Line("var recurrentBias = directionBias.narrow(0, 4 * hiddenSize, 4 * hiddenSize);");
        builder.Line("var hidden = torch.zeros(new long[] { batchSize, hiddenSize }, dtype: input.dtype, device: input.device);");
        builder.Line("var cell = torch.zeros(new long[] { batchSize, hiddenSize }, dtype: input.dtype, device: input.device);");
        builder.Line("var sequenceOutputs = new global::TorchSharp.torch.Tensor[(int)sequenceLength];");
        builder.Line("for (long step = 0; step < sequenceLength; step++)");
        builder.Line("{");
        builder.Indent++;
        builder.Line("var timeIndex = reverse ? sequenceLength - step - 1 : step;");
        builder.Line("var inputGates = torch.matmul(");
        builder.Indent++;
        builder.Line("input.select(0, timeIndex),");
        builder.Line("inputWeights.transpose(0, 1)");
        builder.Indent--;
        builder.Line(");");
        builder.Line("var recurrentGates = torch.matmul(");
        builder.Indent++;
        builder.Line("hidden,");
        builder.Line("recurrent.transpose(0, 1)");
        builder.Indent--;
        builder.Line(");");
        builder.Line("var gates = inputGates + inputBias + recurrentGates + recurrentBias;");
        builder.Line("var inputGate = torch.sigmoid(gates.narrow(1, 0, hiddenSize));");
        builder.Line("var outputGate = torch.sigmoid(gates.narrow(1, hiddenSize, hiddenSize));");
        builder.Line("var forgetGate = torch.sigmoid(gates.narrow(1, 2 * hiddenSize, hiddenSize));");
        builder.Line("var cellGate = torch.tanh(gates.narrow(1, 3 * hiddenSize, hiddenSize));");
        builder.Line("if (inputForget != 0)");
        builder.Line("{");
        builder.Indent++;
        builder.Line("inputGate = 1 - forgetGate;");
        builder.Indent--;
        builder.Line("}");
        builder.Line("cell = forgetGate * cell + inputGate * cellGate;");
        builder.Line("hidden = outputGate * torch.tanh(cell);");
        builder.Line("sequenceOutputs[(int)timeIndex] = hidden;");
        builder.Indent--;
        builder.Line("}");
        builder.Line("outputsByDirection[directionIndex] = sequenceOutputs;");
        builder.Line("finalHidden[directionIndex] = hidden;");
        builder.Line("finalCell[directionIndex] = cell;");
        builder.Indent--;
        builder.Line("}");
        builder.Line("var directionSequences = outputsByDirection.Select(sequence => torch.stack(sequence, 0)).ToArray();");
        builder.Line("var sequenceOutput = torch.stack(directionSequences, 1);");
        builder.Line("var hiddenOutput = torch.stack(finalHidden, 0);");
        builder.Line("var cellOutput = torch.stack(finalCell, 0);");
        builder.Line("return new[] { sequenceOutput, hiddenOutput, cellOutput };");
        builder.Indent--;
        builder.Line("}");

        return builder.ToString();
    }
}
