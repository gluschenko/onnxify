using Onnxify;
using Onnxify.Compiler.Helpers;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

internal sealed class GruOperator() : CompilerOperator<Onnxify.GRU>(CompilerOperatorIdentity.Onnx("GRU"))
{
    private static readonly string[] _attributes =
    [
        "activation_alpha",
        "activation_beta",
        "activations",
        "clip",
        "direction",
        "hidden_size",
        "layout",
        "linear_before_reset",
    ];
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.nn.functional.gru")];
    public override int MinimumInputCount => 3;
    public override int MaximumInputCount => 6;
    public override int MinimumOutputCount => 1;
    public override int MaximumOutputCount => 2;
    public override IReadOnlyList<string> AttributeNames => _attributes;
    protected override bool AllowsEmptyOptionalInputs => true;
    protected override bool AllowsEmptyOptionalOutputs => true;

    public override IReadOnlyCollection<string> PrintTorchSharpHelpers()
    {
        return
        [
            CompilerRecurrentDirection.PrintTorchSharpHelper(),
            PrintOnnxGruHelper(),
        ];
    }

    protected override string PrintTorchSharp(Onnxify.GRU node, CompilerSourceSpan? span)
    {
        if ((node.Layout ?? 0) != 0
            || node.Clip is not null
            || (node.Activations?.Length ?? 0) > 0
            || (node.ActivationAlpha?.Length ?? 0) > 0
            || (node.ActivationBeta?.Length ?? 0) > 0)
        {
            throw Unsupported(span, "GRU lowering supports layout=0, default activations, and no clipping.");
        }
        var values = new[] { node.X, node.W, node.R, node.B, node.SequenceLens, node.InitialH }
            .Select(static edge => edge is null || string.IsNullOrEmpty(edge.Name) ? "null" : CompilerCSharpNaming.Identifier(edge.Name)).ToArray();
        var hidden = node.HiddenSize ?? throw Unsupported(span, "GRU requires a positive hidden_size attribute.");
        var result = CompilerTorchSharpCall.Format(
            methodName: "RunOnnxGru",
            arguments:
            [
                $"input: {values[0]}",
                $"weights: {values[1]}",
                $"recurrentWeights: {values[2]}",
                $"bias: {values[3]}",
                $"sequenceLengths: {values[4]}",
                $"initialHidden: {values[5]}",
                $"hiddenSize: {hidden}L",
                $"direction: \"{node.Direction ?? "forward"}\"",
                $"linearBeforeReset: {node.LinearBeforeReset ?? 0}L",
            ]
        );

        return result;
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (context.CallName != "torch.nn.functional.gru" || context.Invocation is not { Arguments.Count: >= 3 and <= 9 } call)
        {
            return false;
        }
        var args = call.Arguments;
        var values = new List<CompilerValueReference>
        {
            context.RequireTensorReference(args[0], OnnxName),
            context.RequireTensorReference(args[1], OnnxName),
            context.RequireTensorReference(args[2], OnnxName),
        };
        for (var index = 3; index < 6; index++)
        {
            values.Add(args.Count > index && args[index] is not CompilerLiteralExpression { Literal: CompilerNullLiteral }
                ? context.RequireTensorReference(args[index], OnnxName)
                : new CompilerValueReference(string.Empty, isEmptyOptional: true));
        }
        var hiddenSize = args.Count > 6 ? StaticInt64Vector.ReadScalar(args[6], context, "GRU hidden_size") : 0L;
        var direction = args.Count > 7
            && args[7] is CompilerLiteralExpression { Literal: CompilerStringLiteral directionLiteral }
                ? directionLiteral.Value
                : "forward";
        var linearBeforeReset = args.Count > 8 ? StaticInt64Vector.ReadScalar(args[8], context, "GRU linear_before_reset") : 0L;
        if (hiddenSize <= 0 || !CompilerRecurrentDirection.IsSupported(direction))
            throw context.Unsupported(expression, "GRU requires a positive hidden_size and a valid direction.");
        var attributes = new[]
        {
            new CompilerAttribute("hidden_size", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, hiddenSize)),
            new CompilerAttribute("direction", new CompilerStringLiteral(direction)),
            new CompilerAttribute("linear_before_reset", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, linearBeforeReset)),
        };
        context.AddOperation(
            compilerOperator: this,
            inputs: values,
            attributes: attributes,
            span: expression.Span
        );
        return true;
    }
    protected override string PrintTorchSharp(
        Onnxify.GRU node,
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

    private static string PrintOnnxGruHelper()
    {
        var builder = new CompilerCSharpCodeBuilder();
        builder.Line("private static global::TorchSharp.torch.Tensor[] RunOnnxGru(");
        builder.Indent++;
        builder.Line("global::TorchSharp.torch.Tensor input,");
        builder.Line("global::TorchSharp.torch.Tensor weights,");
        builder.Line("global::TorchSharp.torch.Tensor recurrentWeights,");
        builder.Line("global::TorchSharp.torch.Tensor? bias,");
        builder.Line("global::TorchSharp.torch.Tensor? sequenceLengths,");
        builder.Line("global::TorchSharp.torch.Tensor? initialHidden,");
        builder.Line("long hiddenSize,");
        builder.Line("string direction,");
        builder.Line("long linearBeforeReset");
        builder.Indent--;
        builder.Line(")");
        builder.Line("{");
        builder.Indent++;
        builder.Line("var directionCount = GetOnnxDirectionCount(direction);");
        builder.Line("var sequenceLength = input.shape[0];");
        builder.Line("var batchSize = input.shape[1];");
        builder.Line("var outputsByDirection = new global::TorchSharp.torch.Tensor[directionCount][];");
        builder.Line("var finalHidden = new global::TorchSharp.torch.Tensor[directionCount];");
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
        builder.Line("new long[] { directionCount, 6 * hiddenSize },");
        builder.Line("dtype: input.dtype,");
        builder.Line("device: input.device");
        builder.Indent--;
        builder.Line(").select(0, directionIndex)");
        builder.Line(": bias.select(0, directionIndex);");
        builder.Indent--;
        builder.Line("var inputBias = directionBias.narrow(0, 0, 3 * hiddenSize);");
        builder.Line("var recurrentBias = directionBias.narrow(0, 3 * hiddenSize, 3 * hiddenSize);");
        builder.Line("var hidden = initialHidden is null");
        builder.Indent++;
        builder.Line("? torch.zeros(");
        builder.Indent++;
        builder.Line("new long[] { directionCount, batchSize, hiddenSize },");
        builder.Line("dtype: input.dtype,");
        builder.Line("device: input.device");
        builder.Indent--;
        builder.Line(").select(0, directionIndex)");
        builder.Line(": initialHidden.select(0, directionIndex);");
        builder.Indent--;
        builder.Line("var sequenceOutputs = new global::TorchSharp.torch.Tensor[(int)sequenceLength];");
        builder.Line("for (long step = 0; step < sequenceLength; step++)");
        builder.Line("{");
        builder.Indent++;
        builder.Line("var timeIndex = reverse ? sequenceLength - step - 1 : step;");
        builder.Line("var currentInput = input.select(0, timeIndex);");
        builder.Line("var inputGates = torch.matmul(currentInput, inputWeights.transpose(0, 1)) + inputBias;");
        builder.Line("var recurrentGates = torch.matmul(hidden, recurrent.transpose(0, 1)) + recurrentBias;");
        builder.Line("var updateGate = torch.sigmoid(inputGates.narrow(1, 0, hiddenSize) + recurrentGates.narrow(1, 0, hiddenSize));");
        builder.Line("var resetGate = torch.sigmoid(inputGates.narrow(1, hiddenSize, hiddenSize) + recurrentGates.narrow(1, hiddenSize, hiddenSize));");
        builder.Line("var candidateInput = inputGates.narrow(1, 2 * hiddenSize, hiddenSize);");
        builder.Line("var candidateRecurrent = recurrentGates.narrow(1, 2 * hiddenSize, hiddenSize);");
        builder.Line("var candidate = linearBeforeReset != 0");
        builder.Indent++;
        builder.Line("? torch.tanh(candidateInput + resetGate * candidateRecurrent)");
        builder.Line(": torch.tanh(");
        builder.Indent++;
        builder.Line("candidateInput");
        builder.Line("+ torch.matmul(");
        builder.Indent++;
        builder.Line("resetGate * hidden,");
        builder.Line("recurrent.narrow(0, 2 * hiddenSize, hiddenSize).transpose(0, 1)");
        builder.Indent--;
        builder.Line(")");
        builder.Line("+ recurrentBias.narrow(0, 2 * hiddenSize, hiddenSize)");
        builder.Indent--;
        builder.Line(");");
        builder.Indent--;
        builder.Line("var nextHidden = (1 - updateGate) * candidate + updateGate * hidden;");
        builder.Line("if (sequenceLengths is null)");
        builder.Line("{");
        builder.Indent++;
        builder.Line("hidden = nextHidden;");
        builder.Indent--;
        builder.Line("}");
        builder.Line("else");
        builder.Line("{");
        builder.Indent++;
        builder.Line("var active = sequenceLengths > timeIndex;");
        builder.Line("hidden = torch.where(active.unsqueeze(1), nextHidden, hidden);");
        builder.Indent--;
        builder.Line("}");
        builder.Line("sequenceOutputs[(int)timeIndex] = hidden;");
        builder.Indent--;
        builder.Line("}");
        builder.Line("outputsByDirection[directionIndex] = sequenceOutputs;");
        builder.Line("finalHidden[directionIndex] = hidden;");
        builder.Indent--;
        builder.Line("}");
        builder.Line("var directionSequences = outputsByDirection.Select(sequence => torch.stack(sequence, 0)).ToArray();");
        builder.Line("var sequenceOutput = torch.stack(directionSequences, 1);");
        builder.Line("var hiddenOutput = torch.stack(finalHidden, 0);");
        builder.Line("return new[] { sequenceOutput, hiddenOutput };");
        builder.Indent--;
        builder.Line("}");

        return builder.ToString();
    }
}
