namespace Onnxify.Compiler;

using Onnxify;

/// <summary>
/// Internal mutable construction helper used by future frontends and by compiler tests.
/// </summary>
internal sealed class CompilerComputationTreeBuilder
{
    private readonly List<CompilerValue> _inputs = [];
    private readonly List<CompilerValue> _outputs = [];
    private readonly List<CompilerValue> _intermediateValues = [];
    private readonly List<CompilerStateMember> _parameters = [];
    private readonly List<CompilerStateMember> _buffers = [];
    private readonly List<CompilerStateMember> _initializers = [];
    private readonly List<CompilerComputationStep> _operations = [];
    private readonly List<CompilerComputationBlock> _blocks = [];
    private readonly List<KeyValuePair<string, string>> _metadata = [];
    private readonly List<CompilerValue> _captures = [];
    private readonly List<CompilerQuantizationAnnotation> _quantizationAnnotations = [];
    private readonly HashSet<string> _operationNames = new(StringComparer.Ordinal);
    private readonly HashSet<string> _blockNames = new(StringComparer.Ordinal);
    private CompilerBlockStatement? _syntaxBody;
    private CompilerModelEnvelope? _modelEnvelope;
    private string _document = string.Empty;

    public CompilerComputationTreeBuilder(string? name = null)
    {
        Name = name ?? string.Empty;
    }

    public string Name { get; }

    public void AddInput(CompilerValue value)
    {
        AddUniqueValue(_inputs, value, "input");
    }

    public void AddOutput(CompilerValue value)
    {
        AddUniqueValue(_outputs, value, "output");
    }

    public bool HasInput(string name)
    {
        return _inputs.Any(x => string.Equals(x.Name, name, StringComparison.Ordinal));
    }

    public bool HasOutput(string name)
    {
        return _outputs.Any(x => string.Equals(x.Name, name, StringComparison.Ordinal));
    }

    public string NextValueName(string prefix)
    {
        for (var index = 0; ; index++)
        {
            var candidate = $"{prefix}_{index}";
            if (IsKnownReference(candidate)
                || _operationNames.Contains(candidate)
                || _operations.SelectMany(GetReferences).Any(reference => string.Equals(reference.Name, candidate, StringComparison.Ordinal)))
            {
                continue;
            }

            return candidate;
        }
    }

    public void AddIntermediateValue(CompilerValue value)
    {
        AddUniqueValue(_intermediateValues, value, "intermediate value");
    }

    public void AddCapture(CompilerValue value)
    {
        AddUniqueValue(_captures, value, "capture");
    }

    public void SetModelEnvelope(CompilerModelEnvelope envelope)
    {
        CompilerStructural.RequireNotNull(envelope, nameof(envelope));
        _modelEnvelope = envelope;
    }

    public void SetDocument(string document)
    {
        _document = document ?? string.Empty;
    }

    public void AddQuantizationAnnotation(CompilerQuantizationAnnotation annotation)
    {
        CompilerStructural.RequireNotNull(annotation, nameof(annotation));
        if (_quantizationAnnotations.Any(x => string.Equals(x.TensorName, annotation.TensorName, StringComparison.Ordinal)))
        {
            throw new ArgumentException($"Duplicate quantization annotation '{annotation.TensorName}'.", nameof(annotation));
        }

        _quantizationAnnotations.Add(annotation);
    }

    public void AddStateMember(CompilerStateMember member)
    {
        CompilerStructural.RequireNotNull(member, nameof(member));

        var target = member.Kind switch
        {
            CompilerStateMemberKind.Parameter => _parameters,
            CompilerStateMemberKind.Buffer => _buffers,
            CompilerStateMemberKind.Initializer => _initializers,
            _ => throw new System.ArgumentOutOfRangeException(nameof(member)),
        };

        if (target.Any(x => string.Equals(x.Name, member.Name, StringComparison.Ordinal)))
        {
            throw new ArgumentException($"Duplicate {member.Kind} name '{member.Name}'.", nameof(member));
        }

        target.Add(member);
    }

    public void RemoveUnusedCompositeInitializers(IEnumerable<string> candidateNames)
    {
        var candidates = candidateNames.ToHashSet(StringComparer.Ordinal);
        if (candidates.Count == 0)
        {
            return;
        }

        var referencedNames = _outputs.Select(static value => value.Name)
            .Concat(_operations.SelectMany(GetReferences).Select(static reference => reference.Name))
            .Concat(_operations.OfType<CompilerOnnxStep>().SelectMany(static operation => GetNestedGraphReferences(operation.Node)))
            .ToHashSet(StringComparer.Ordinal);
        _initializers.RemoveAll(member => candidates.Contains(member.Name) && !referencedNames.Contains(member.Name));
    }

    private static IEnumerable<string> GetNestedGraphReferences(OnnxNode node)
    {
        foreach (var attribute in node.Attributes)
        {
            foreach (var graph in GetGraphs(attribute.GetValue()))
            {
                foreach (var nestedNode in graph.Nodes)
                {
                    foreach (var edge in nestedNode.Inputs.Concat(nestedNode.Outputs))
                    {
                        yield return edge.Name;
                    }

                    foreach (var nestedReference in GetNestedGraphReferences(nestedNode))
                    {
                        yield return nestedReference;
                    }
                }

                foreach (var output in graph.Outputs)
                {
                    yield return output.Name;
                }
            }
        }
    }

    private static IEnumerable<OnnxGraph> GetGraphs(object value)
    {
        if (value is OnnxGraph graph)
        {
            yield return graph;
            yield break;
        }

        if (value is IEnumerable<OnnxGraph> graphs)
        {
            foreach (var nestedGraph in graphs)
            {
                yield return nestedGraph;
            }
        }
    }

    public void AddOperation(CompilerComputationStep operation)
    {
        CompilerStructural.RequireNotNull(operation, nameof(operation));
        if (!_operationNames.Add(operation.Name))
        {
            throw new ArgumentException($"Duplicate operation name '{operation.Name}'.", nameof(operation));
        }

        foreach (var reference in GetReferences(operation))
        {
            if (!reference.IsEmptyOptional && !IsKnownReference(reference.Name))
            {
                throw new ArgumentException($"Operation '{operation.Name}' references unknown value '{reference.Name}'.", nameof(operation));
            }
        }

        _operations.Add(operation);
    }

    public void AddBlock(CompilerComputationBlock block)
    {
        CompilerStructural.RequireNotNull(block, nameof(block));
        if (!_blockNames.Add(block.Name))
        {
            throw new ArgumentException($"Duplicate block name '{block.Name}'.", nameof(block));
        }

        _blocks.Add(block);
    }

    public void SetSyntaxBody(CompilerBlockStatement body)
    {
        CompilerStructural.RequireNotNull(body, nameof(body));
        _syntaxBody = body;
    }

    public void AddMetadata(string key, string value)
    {
        if (string.IsNullOrWhiteSpace(key))
        {
            throw new ArgumentException("Metadata key cannot be empty.", nameof(key));
        }

        if (_metadata.Any(x => string.Equals(x.Key, key, StringComparison.Ordinal)))
        {
            throw new ArgumentException($"Duplicate metadata key '{key}'.", nameof(key));
        }

        _metadata.Add(new KeyValuePair<string, string>(key, value ?? string.Empty));
    }

    public CompilerComputationTree Build()
    {
        var result = new CompilerComputationTree(
            name: Name,
            inputs: _inputs,
            outputs: _outputs,
            intermediateValues: _intermediateValues,
            parameters: _parameters,
            buffers: _buffers,
            initializers: _initializers,
            operations: _operations,
            blocks: _blocks,
            syntaxBody: _syntaxBody,
            metadata: _metadata,
            captures: _captures,
            modelEnvelope: _modelEnvelope,
            quantizationAnnotations: _quantizationAnnotations,
            document: _document);
        return result;
    }

    private bool IsKnownReference(string name)
    {
        var result = _inputs.Concat(_outputs).Concat(_intermediateValues).Concat(_captures).Any(x => string.Equals(x.Name, name, StringComparison.Ordinal))
            || _parameters.Concat(_buffers).Concat(_initializers).Any(x => string.Equals(x.Name, name, StringComparison.Ordinal));
        return result;
    }

    private static void AddUniqueValue(List<CompilerValue> target, CompilerValue value, string kind)
    {
        CompilerStructural.RequireNotNull(value, nameof(value));
        if (target.Any(x => string.Equals(x.Name, value.Name, StringComparison.Ordinal)))
        {
            throw new ArgumentException($"Duplicate {kind} name '{value.Name}'.", nameof(value));
        }

        target.Add(value);
    }

    private static IEnumerable<CompilerValueReference> GetReferences(CompilerComputationStep operation)
    {
        return operation switch
        {
            CompilerOnnxStep node => node.Inputs.Concat(node.Outputs),
            CompilerModuleCall call => call.Inputs.Concat(call.Outputs),
            _ => Array.Empty<CompilerValueReference>(),
        };
    }
}
