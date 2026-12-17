using Microsoft.CodeAnalysis.CSharp.Syntax;
using Onnxify.Compiler.Operators;

namespace Onnxify.Compiler;

internal static class CompilerOperatorRegistry
{
    private static readonly CompilerOperator[] _operators =
    [
        new FloorDivideOperator(),
        new AbsOperator(),
        new AddOperator(),
        new AddCdivOperator(),
        new AddCmulOperator(),
        new AngleOperator(),
        new BitwiseAndOperator(),
        new BitwiseNotOperator(),
        new BitwiseOrOperator(),
        new BitwiseXorOperator(),
        new BitwiseLeftShiftCompositeOperator(),
        new BitwiseRightShiftCompositeOperator(),
        new BitShiftOperator(),
        new AcosOperator(),
        new AcoshOperator(),
        new AsinOperator(),
        new AsinhOperator(),
        new AtanOperator(),
        new AtanhOperator(),
        new CeilOperator(),
        new CastOperator(),
        new CastLikeOperator(),
        new ConcatOperator(),
        new ClipOperator(),
        new ConstantOperator(),
        new ConvOperator(),
        new ConvTransposeOperator(),
        new CosOperator(),
        new CoshOperator(),
        new ExpOperator(),
        new Exp2Operator(),
        new ExpandOperator(),
        new FloorOperator(),
        new FracOperator(),
        new FlattenOperator(),
        new GlobalAveragePoolOperator(),
        new GatherOperator(),
        new GatherElementsOperator(),
        new IdentityOperator(),
        new IfOperator(),
        new LayerNormalizationOperator(),
        new LoopOperator(),
        new LrnOperator(),
        new MaxPoolOperator(),
        new QuantizeLinearOperator(),
        new DequantizeLinearOperator(),
        new FakeQuantizePerTensorOperator(),
        new FakeQuantizePerChannelOperator(),
        new LogOperator(),
        new Log1pOperator(),
        new Log10Operator(),
        new LogAddExpOperator(),
        new LogAddExp2Operator(),
        new Log2Operator(),
        new LstmOperator(),
        new LerpOperator(),
        new ModOperator(),
        new MatMulOperator(),
        new GemmOperator(),
        new NegOperator(),
        new SubOperator(),
        new SinOperator(),
        new SliceOperator(),
        new SplitOperator(),
        new SinhOperator(),
        new SqrtOperator(),
        new TanOperator(),
        new TileOperator(),
        new MulOperator(),
        new DivOperator(),
        new Deg2RadOperator(),
        new EqualOperator(),
        new PowOperator(),
        new GreaterOperator(),
        new GreaterOrEqualOperator(),
        new LessOperator(),
        new LessOrEqualOperator(),
        new MaxOperator(),
        new MinOperator(),
        new AndOperator(),
        new OrOperator(),
        new XorOperator(),
        new NotOperator(),
        new NotEqualOperator(),
        new WhereOperator(),
        new ReciprocalOperator(),
        new Rad2DegOperator(),
        new RsqrtOperator(),
        new ReshapeOperator(),
        new SqueezeOperator(),
        new UnsqueezeOperator(),
        new RoundOperator(),
        new RoundDecimalsOperator(),
        new SincOperator(),
        new SignOperator(),
        new TorchSignOperator(),
        new TruncOperator(),
        new FmodOperator(),
        new ErfOperator(),
        new ErfcOperator(),
        new Expm1Operator(),
        new IsNaNOperator(),
        new IsInfOperator(),
        new IsFiniteOperator(),
        new HeavisideOperator(),
        new XLogYOperator(),
        new LogitOperator(),
        new IsCloseOperator(),
        new CeluOperator(),
        new EluOperator(),
        new GeluOperator(),
        new HardSigmoidOperator(),
        new HardSwishOperator(),
        new LeakyReluOperator(),
        new MishOperator(),
        new PReluOperator(),
        new ReluOperator(),
        new Relu6Operator(),
        new ReduceSumOperator(),
        new ReduceMaxOperator(),
        new ReduceMeanOperator(),
        new ResizeOperator(),
        new PadOperator(),
        new ScatterNDOperator(),
        new TopKOperator(),
        new BatchNormalizationOperator(),
        new GruOperator(),
        new SeluOperator(),
        new SigmoidOperator(),
        new ShapeOperator(),
        new SoftmaxOperator(),
        new DropoutOperator(),
        new SoftplusOperator(),
        new SoftsignOperator(),
        new SwishOperator(),
        new TransposeOperator(),
        new TanhOperator(),
        new ThresholdedReluOperator(),
    ];

    private static readonly IReadOnlyDictionary<CompilerOperatorIdentity, CompilerOperator> _onnx = BuildOnnxIndex(_operators);
    private static readonly IReadOnlyDictionary<Type, CompilerOperator> _nodeTypes = BuildNodeTypeIndex(_operators);
    private static readonly IReadOnlyDictionary<string, CompilerOperator> _calls = BuildCallIndex();
    private static readonly IReadOnlyDictionary<string, CompilerOperator> _binary = BuildFormIndex(CompilerTorchSharpFormKind.Binary);
    private static readonly IReadOnlyDictionary<string, CompilerOperator> _unary = BuildFormIndex(CompilerTorchSharpFormKind.Unary);

    public static bool TryGetOnnx(string domain, string name, out CompilerOperator? compilerOperator)
    {
        return _onnx.TryGetValue(CompilerOperatorIdentity.Onnx(name, NormalizeDomain(domain)), out compilerOperator);
    }

    public static bool TryGetOnnx(OnnxNode node, out CompilerOperator? compilerOperator)
    {
        var identity = CompilerOperatorIdentity.Onnx(node.OpType, NormalizeDomain(node.Domain));
        if (_nodeTypes.TryGetValue(node.GetType(), out compilerOperator)
            && compilerOperator.Identity.Equals(identity)
            && compilerOperator.Accepts(node))
        {
            return true;
        }

        if (TryGetOnnx(node.Domain, node.OpType, out compilerOperator)
            && compilerOperator is not null
            && compilerOperator.Accepts(node))
        {
            return true;
        }

        compilerOperator = null;
        return false;
    }

    public static bool TryRewriteTorchSharpModuleCall(
        CompilerTorchSharpChildModuleDescriptor childModule,
        string childName,
        InvocationExpressionSyntax invocation,
        out ExpressionSyntax? rewrittenExpression)
    {
        foreach (var compilerOperator in _operators)
        {
            if (compilerOperator.TryRewriteTorchSharpModuleCall(
                    childModule: childModule,
                    childName: childName,
                    invocation: invocation,
                    rewrittenExpression: out rewrittenExpression
                ))
            {
                return true;
            }
        }

        rewrittenExpression = null;
        return false;
    }

    public static bool TryGetTorchSharp(string name, out CompilerOperator? compilerOperator)
    {
        return _calls.TryGetValue(name, out compilerOperator);
    }

    public static bool TryScanOnnxSubgraph(
        CompilerOnnxSubgraphScanContext context,
        out CompilerOnnxStep? operation,
        out int consumedNodeCount)
    {
        CompilerOnnxStep? matchedOperation = null;
        var matchedNodeCount = 0;
        foreach (var compilerOperator in _operators)
        {
            if (!compilerOperator.TryScanOnnxSubgraph(context, out var candidate, out var candidateNodeCount))
            {
                continue;
            }

            if (candidate is null || candidateNodeCount <= 0)
            {
                throw new InvalidOperationException(
                    $"Compiler operator '{compilerOperator.OnnxName}' returned an invalid ONNX subgraph match.");
            }

            if (matchedOperation is not null)
            {
                operation = null;
                consumedNodeCount = 0;
                return false;
            }

            matchedOperation = candidate;
            matchedNodeCount = candidateNodeCount;
        }

        operation = matchedOperation;
        consumedNodeCount = matchedNodeCount;
        return matchedOperation is not null;
    }

    public static bool TryGetTorchSharpBinaryOperator(string token, out CompilerOperator? compilerOperator)
    {
        return _binary.TryGetValue(token, out compilerOperator);
    }

    public static bool TryGetTorchSharpUnaryOperator(string token, out CompilerOperator? compilerOperator)
    {
        return _unary.TryGetValue(token, out compilerOperator);
    }

    public static bool TryGetTorchSharpCall(CompilerExpression target, out CompilerOperator? compilerOperator, out CompilerExpression? receiver)
    {
        receiver = null;
        if (TryGetMemberPath(target, out var name) && TryGetTorchSharp(name, out compilerOperator))
        {
            return true;
        }

        compilerOperator = null;
        if (target is CompilerMemberAccessExpression member
            && member.Target is CompilerReferenceExpression or CompilerMemberAccessExpression
            && TryGetTorchSharp($"Tensor.{member.MemberName}", out compilerOperator))
        {
            receiver = member.Target;
            return true;
        }

        return false;
    }

    public static string GetTorchSharpCallName(CompilerExpression target, CompilerExpression? receiver)
    {
        return receiver is not null && target is CompilerMemberAccessExpression member
            ? $"Tensor.{member.MemberName}"
            : TryGetMemberPath(target, out var name) ? name : string.Empty;
    }

    internal static IReadOnlyDictionary<CompilerOperatorIdentity, CompilerOperator> BuildOnnxIndex(IEnumerable<CompilerOperator> operators)
    {
        return BuildIndex(operators, static compilerOperator => compilerOperator.Identity, "ONNX identity");
    }

    internal static IReadOnlyDictionary<Type, CompilerOperator> BuildNodeTypeIndex(IEnumerable<CompilerOperator> operators)
    {
        var index = new Dictionary<Type, CompilerOperator>();
        foreach (var compilerOperator in operators)
        {
            if (compilerOperator.NodeType == typeof(OnnxNode))
            {
                continue;
            }

            if (index.ContainsKey(compilerOperator.NodeType))
            {
                throw new InvalidOperationException($"Duplicate compiler node type '{compilerOperator.NodeType.FullName}'.");
            }

            index.Add(compilerOperator.NodeType, compilerOperator);
        }

        return index;
    }

    private static IReadOnlyDictionary<string, CompilerOperator> BuildCallIndex()
    {
        return BuildFormIndex(CompilerTorchSharpFormKind.Call);
    }

    internal static IReadOnlyDictionary<string, CompilerOperator> BuildFormIndex(CompilerTorchSharpFormKind kind)
    {
        return BuildFormIndex(_operators, kind);
    }

    internal static IReadOnlyDictionary<string, CompilerOperator> BuildFormIndex(IEnumerable<CompilerOperator> operators, CompilerTorchSharpFormKind kind)
    {
        var index = new Dictionary<string, CompilerOperator>(StringComparer.Ordinal);
        foreach (var compilerOperator in operators)
        {
            foreach (var form in compilerOperator.TorchSharpForms.Where(form => form.Kind == kind))
            {
                if (index.ContainsKey(form.Name))
                {
                    throw new InvalidOperationException($"Duplicate compiler operator {kind} '{form.Name}'.");
                }

                index.Add(form.Name, compilerOperator);
            }
        }

        return index;
    }

    private static IReadOnlyDictionary<CompilerOperatorIdentity, CompilerOperator> BuildIndex(
        IEnumerable<CompilerOperator> items,
        Func<CompilerOperator, CompilerOperatorIdentity> keySelector,
        string keyDescription
    )
    {
        var index = new Dictionary<CompilerOperatorIdentity, CompilerOperator>();
        foreach (var compilerOperator in items)
        {
            var key = keySelector(compilerOperator);
            if (index.ContainsKey(key))
            {
                throw new InvalidOperationException($"Duplicate compiler operator {keyDescription} '{key}'.");
            }

            index.Add(key, compilerOperator);
        }

        return index;
    }

    private static string NormalizeDomain(string domain)
    {
        return string.Equals(domain, "ai.onnx", StringComparison.Ordinal) ? string.Empty : domain ?? string.Empty;
    }

    internal static bool TryGetMemberPath(CompilerExpression expression, out string name)
    {
        if (expression is CompilerReferenceExpression reference)
        {
            name = reference.Name;
            return true;
        }

        if (expression is CompilerMemberAccessExpression member && TryGetMemberPath(member.Target, out var prefix))
        {
            name = $"{prefix}.{member.MemberName}";
            return true;
        }

        name = string.Empty;
        return false;
    }
}
