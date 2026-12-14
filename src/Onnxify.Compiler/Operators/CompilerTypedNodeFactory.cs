namespace Onnxify.Compiler.Operators
{
    internal static class CompilerTypedNodeFactory
    {
        public static Onnxify.CastLike CreateCastLike(
            string name,
            IOnnxGraphEdge input,
            IOnnxGraphEdge targetType,
            IOnnxGraphEdge output)
        {
            return new Onnxify.CastLike(name, new Onnxify.CastLikeInputOutputOptions
            {
                Input = input,
                TargetType = targetType,
                Output = output,
            });
        }

        private delegate OnnxNode CompilerNodeFactory(
            string name,
            IReadOnlyList<IOnnxGraphEdge?> inputs,
            IReadOnlyList<IOnnxGraphEdge?> outputs,
            IReadOnlyList<OnnxAttribute> attributes
        );

        private static readonly IReadOnlyDictionary<Type, CompilerNodeFactory> _factories =
            new Dictionary<Type, CompilerNodeFactory>
            {
                [typeof(Onnxify.Abs)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Abs(
                        name,
                        new Onnxify.AbsInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Acos)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Acos(
                        name,
                        new Onnxify.AcosInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Acosh)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Acosh(
                        name,
                        new Onnxify.AcoshInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Add)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Add(
                        name,
                        new Onnxify.AddInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.And)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.And(
                        name,
                        new Onnxify.AndInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.Asin)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Asin(
                        name,
                        new Onnxify.AsinInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Asinh)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Asinh(
                        name,
                        new Onnxify.AsinhInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Atan)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Atan(
                        name,
                        new Onnxify.AtanInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Atanh)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Atanh(
                        name,
                        new Onnxify.AtanhInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Cast)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Cast(
                        name,
                        new Onnxify.CastInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            RoundMode = (string?)attributes.GetValueOrDefault("round_mode"),
                            Saturate = (long?)attributes.GetValueOrDefault("saturate"),
                            To = (long)(attributes.GetValueOrDefault("to") ?? throw new InvalidOperationException($"Missing value 'to'")),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.CastLike)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.CastLike(name, new Onnxify.CastLikeInputOutputOptions
                    {
                        Input = inputs[0] ?? throw new InvalidOperationException("Missing input"),
                        TargetType = inputs[1] ?? throw new InvalidOperationException("Missing target type"),
                        Output = outputs[0] ?? throw new InvalidOperationException("Missing output"),
                        RoundMode = GetReferenceAttribute<string>(attributes, "round_mode") ?? "up",
                        Saturate = GetAttribute<long>(attributes, "saturate") ?? 1L,
                    });
                },
                [typeof(Onnxify.Clip)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    return new Onnxify.Clip(
                        name,
                        new Onnxify.ClipInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Min = inputs.Count > 1 && !string.IsNullOrEmpty(inputs[1]?.Name) ? inputs[1] : null,
                            Max = inputs.Count > 2 && !string.IsNullOrEmpty(inputs[2]?.Name) ? inputs[2] : null,
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Concat)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Concat(
                        name,
                        new Onnxify.ConcatInputOutputOptions
                        {
                            In = inputs.Select(input => input ?? throw new InvalidOperationException("Missing required variadic input 'in'")).ToArray(),
                            Axis = (long)(attributes.GetValueOrDefault("axis") ?? throw new InvalidOperationException("Missing required attribute 'axis'")),
                            ConcatResult = outputs[0] ?? throw new InvalidOperationException("Missing required output 'concat_result'"),
                        }
                    );
                },
                [typeof(Onnxify.Ceil)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Ceil(
                        name,
                        new Onnxify.CeilInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Celu)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Celu(
                        name,
                        new Onnxify.CeluInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Alpha = (float?)attributes.GetValueOrDefault("alpha"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Conv)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Conv(
                        name,
                        new Onnxify.ConvInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            W = inputs[1] ?? throw new InvalidOperationException("Missing required input 'W'"),
                            B = inputs.Count > 2 && !string.IsNullOrEmpty(inputs[2]?.Name) ? inputs[2] : null,
                            AutoPad = (string?)attributes.GetValueOrDefault("auto_pad"),
                            Dilations = (long[]?)attributes.GetValueOrDefault("dilations"),
                            Group = (long?)attributes.GetValueOrDefault("group"),
                            KernelShape = (long[]?)attributes.GetValueOrDefault("kernel_shape"),
                            Pads = (long[]?)attributes.GetValueOrDefault("pads"),
                            Strides = (long[]?)attributes.GetValueOrDefault("strides"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.GatherElements)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.GatherElements(name, new Onnxify.GatherElementsInputOutputOptions
                    {
                        Data = inputs[0] ?? throw new InvalidOperationException("Missing data"),
                        Indices = inputs[1] ?? throw new InvalidOperationException("Missing indices"),
                        Axis = GetAttribute<long>(attributes, "axis") ?? 0L,
                        Output = outputs[0] ?? throw new InvalidOperationException("Missing output"),
                    });
                },
                [typeof(Onnxify.ReduceMax)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.ReduceMax(name, new Onnxify.ReduceMaxInputOutputOptions
                    {
                        Data = inputs[0] ?? throw new InvalidOperationException("Missing data"),
                        Axes = inputs.Count > 1 && !string.IsNullOrEmpty(inputs[1]?.Name) ? inputs[1] : null,
                        Keepdims = GetAttribute<long>(attributes, "keepdims") ?? 1L,
                        NoopWithEmptyAxes = GetAttribute<long>(attributes, "noop_with_empty_axes") ?? 0L,
                        Reduced = outputs[0] ?? throw new InvalidOperationException("Missing reduced output"),
                    });
                },
                [typeof(Onnxify.ReduceMean)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.ReduceMean(name, new Onnxify.ReduceMeanInputOutputOptions
                    {
                        Data = inputs[0] ?? throw new InvalidOperationException("Missing data"),
                        Axes = inputs.Count > 1 && !string.IsNullOrEmpty(inputs[1]?.Name) ? inputs[1] : null,
                        Keepdims = GetAttribute<long>(attributes, "keepdims") ?? 1L,
                        NoopWithEmptyAxes = GetAttribute<long>(attributes, "noop_with_empty_axes") ?? 0L,
                        Reduced = outputs[0] ?? throw new InvalidOperationException("Missing reduced output"),
                    });
                },
                [typeof(Onnxify.TopK)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.TopK(name, new Onnxify.TopKInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        K = inputs[1] ?? throw new InvalidOperationException("Missing K"),
                        Axis = GetAttribute<long>(attributes, "axis") ?? -1L,
                        Largest = GetAttribute<long>(attributes, "largest") ?? 1L,
                        Sorted = GetAttribute<long>(attributes, "sorted") ?? 1L,
                        Values = outputs[0] ?? throw new InvalidOperationException("Missing values output"),
                        Indices = outputs[1] ?? throw new InvalidOperationException("Missing indices output"),
                    });
                },
                [typeof(Onnxify.Resize)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.Resize(name, new Onnxify.ResizeInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        Roi = inputs.Count > 1 && !string.IsNullOrEmpty(inputs[1]?.Name) ? inputs[1] : null,
                        Scales = inputs.Count > 2 && !string.IsNullOrEmpty(inputs[2]?.Name) ? inputs[2] : null,
                        Sizes = inputs.Count > 3 && !string.IsNullOrEmpty(inputs[3]?.Name) ? inputs[3] : null,
                        Antialias = GetAttribute<long>(attributes, "antialias") ?? 0L,
                        Axes = GetReferenceAttribute<long[]>(attributes, "axes"),
                        CoordinateTransformationMode = GetReferenceAttribute<string>(attributes, "coordinate_transformation_mode") ?? "half_pixel",
                        CubicCoeffA = GetAttribute<float>(attributes, "cubic_coeff_a") ?? -0.75f,
                        ExcludeOutside = GetAttribute<long>(attributes, "exclude_outside") ?? 0L,
                        ExtrapolationValue = GetAttribute<float>(attributes, "extrapolation_value") ?? 0f,
                        KeepAspectRatioPolicy = GetReferenceAttribute<string>(attributes, "keep_aspect_ratio_policy") ?? "stretch",
                        Mode = GetReferenceAttribute<string>(attributes, "mode") ?? "nearest",
                        NearestMode = GetReferenceAttribute<string>(attributes, "nearest_mode") ?? "round_prefer_floor",
                        Y = outputs[0] ?? throw new InvalidOperationException("Missing Y"),
                    });
                },
                [typeof(Onnxify.Pad)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.Pad(name, new Onnxify.PadInputOutputOptions
                    {
                        Data = inputs[0] ?? throw new InvalidOperationException("Missing data"),
                        Pads = inputs.Count > 1 && inputs[1] is { Name.Length: > 0 } padInput ? padInput : throw new InvalidOperationException("Missing pads"),
                        ConstantValue = inputs.Count > 2 && !string.IsNullOrEmpty(inputs[2]?.Name) ? inputs[2] : null,
                        Axes = inputs.Count > 3 && !string.IsNullOrEmpty(inputs[3]?.Name) ? inputs[3] : null,
                        Mode = GetReferenceAttribute<string>(attributes, "mode") ?? "constant",
                        Output = outputs[0] ?? throw new InvalidOperationException("Missing output"),
                    });
                },
                [typeof(Onnxify.ScatterND)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.ScatterND(name, new Onnxify.ScatterNDInputOutputOptions
                    {
                        Data = inputs[0] ?? throw new InvalidOperationException("Missing data"),
                        Indices = inputs[1] ?? throw new InvalidOperationException("Missing indices"),
                        Updates = inputs[2] ?? throw new InvalidOperationException("Missing updates"),
                        Reduction = GetReferenceAttribute<string>(attributes, "reduction") ?? "none",
                        Output = outputs[0] ?? throw new InvalidOperationException("Missing output"),
                    });
                },
                [typeof(Onnxify.BatchNormalization)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.BatchNormalization(name, new Onnxify.BatchNormalizationInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        Scale = inputs[1] ?? throw new InvalidOperationException("Missing scale"),
                        B = inputs[2] ?? throw new InvalidOperationException("Missing B"),
                        InputMean = inputs[3] ?? throw new InvalidOperationException("Missing input mean"),
                        InputVar = inputs[4] ?? throw new InvalidOperationException("Missing input variance"),
                        Epsilon = GetAttribute<float>(attributes, "epsilon") ?? 1e-5f,
                        Momentum = GetAttribute<float>(attributes, "momentum") ?? 0.9f,
                        TrainingMode = GetAttribute<long>(attributes, "training_mode") ?? 0L,
                        Y = outputs[0] ?? throw new InvalidOperationException("Missing Y"),
                        RunningMean = outputs.Count > 1 && !string.IsNullOrEmpty(outputs[1]?.Name) ? outputs[1] : null,
                        RunningVar = outputs.Count > 2 && !string.IsNullOrEmpty(outputs[2]?.Name) ? outputs[2] : null,
                    });
                },
                [typeof(Onnxify.ConvTranspose)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.ConvTranspose(name, new Onnxify.ConvTransposeInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        W = inputs[1] ?? throw new InvalidOperationException("Missing W"),
                        B = inputs.Count > 2 && !string.IsNullOrEmpty(inputs[2]?.Name) ? inputs[2] : null,
                        AutoPad = GetReferenceAttribute<string>(attributes, "auto_pad") ?? "NOTSET",
                        Dilations = GetReferenceAttribute<long[]>(attributes, "dilations"),
                        Group = GetAttribute<long>(attributes, "group") ?? 1L,
                        KernelShape = GetReferenceAttribute<long[]>(attributes, "kernel_shape"),
                        OutputPadding = GetReferenceAttribute<long[]>(attributes, "output_padding"),
                        OutputShape = GetReferenceAttribute<long[]>(attributes, "output_shape"),
                        Pads = GetReferenceAttribute<long[]>(attributes, "pads"),
                        Strides = GetReferenceAttribute<long[]>(attributes, "strides"),
                        Y = outputs[0] ?? throw new InvalidOperationException("Missing Y"),
                    });
                },
                [typeof(Onnxify.GRU)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.GRU(name, new Onnxify.GRUInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        W = inputs[1] ?? throw new InvalidOperationException("Missing W"),
                        R = inputs[2] ?? throw new InvalidOperationException("Missing R"),
                        B = inputs.Count > 3 && !string.IsNullOrEmpty(inputs[3]?.Name) ? inputs[3] : null,
                        SequenceLens = inputs.Count > 4 && !string.IsNullOrEmpty(inputs[4]?.Name) ? inputs[4] : null,
                        InitialH = inputs.Count > 5 && !string.IsNullOrEmpty(inputs[5]?.Name) ? inputs[5] : null,
                        ActivationAlpha = GetReferenceAttribute<float[]>(attributes, "activation_alpha"),
                        ActivationBeta = GetReferenceAttribute<float[]>(attributes, "activation_beta"),
                        Activations = GetReferenceAttribute<string[]>(attributes, "activations"),
                        Clip = GetAttribute<float>(attributes, "clip"),
                        Direction = GetReferenceAttribute<string>(attributes, "direction") ?? "forward",
                        HiddenSize = GetAttribute<long>(attributes, "hidden_size"),
                        Layout = GetAttribute<long>(attributes, "layout") ?? 0L,
                        LinearBeforeReset = GetAttribute<long>(attributes, "linear_before_reset") ?? 0L,
                        Y = outputs.Count > 0 && !string.IsNullOrEmpty(outputs[0]?.Name) ? outputs[0] : null,
                        YH = outputs.Count > 1 && !string.IsNullOrEmpty(outputs[1]?.Name) ? outputs[1] : null,
                    });
                },
                [typeof(Onnxify.Cos)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Cos(
                        name,
                        new Onnxify.CosInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Cosh)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Cosh(
                        name,
                        new Onnxify.CoshInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Div)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Div(
                        name,
                        new Onnxify.DivInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.Elu)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Elu(
                        name,
                        new Onnxify.EluInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Alpha = (float?)attributes.GetValueOrDefault("alpha"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Equal)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Equal(
                        name,
                        new Onnxify.EqualInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.Erf)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Erf(
                        name,
                        new Onnxify.ErfInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Exp)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Exp(
                        name,
                        new Onnxify.ExpInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Floor)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Floor(
                        name,
                        new Onnxify.FloorInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Flatten)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Flatten(
                        name,
                        new Onnxify.FlattenInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Axis = (long?)attributes.GetValueOrDefault("axis"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.GlobalAveragePool)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    return new Onnxify.GlobalAveragePool(
                        name,
                        new Onnxify.GlobalAveragePoolInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Gelu)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Gelu(
                        name,
                        new Onnxify.GeluInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Approximate = (string?)attributes.GetValueOrDefault("approximate"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Gemm)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Gemm(
                        name,
                        new Onnxify.GemmInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = inputs.Count > 2 && !string.IsNullOrEmpty(inputs[2]?.Name) ? inputs[2] : null,
                            Alpha = (float?)attributes.GetValueOrDefault("alpha"),
                            Beta = (float?)attributes.GetValueOrDefault("beta"),
                            TransA = (long?)attributes.GetValueOrDefault("transA"),
                            TransB = (long?)attributes.GetValueOrDefault("transB"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Greater)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Greater(
                        name,
                        new Onnxify.GreaterInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.GreaterOrEqual)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.GreaterOrEqual(
                        name,
                        new Onnxify.GreaterOrEqualInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.HardSigmoid)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.HardSigmoid(
                        name,
                        new Onnxify.HardSigmoidInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Alpha = (float?)attributes.GetValueOrDefault("alpha"),
                            Beta = (float?)attributes.GetValueOrDefault("beta"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.HardSwish)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.HardSwish(
                        name,
                        new Onnxify.HardSwishInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.IsNaN)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.IsNaN(
                        name,
                        new Onnxify.IsNaNInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.IsInf)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.IsInf(
                        name,
                        new Onnxify.IsInfInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            DetectNegative = (long?)attributes.GetValueOrDefault("detect_negative") ?? 1,
                            DetectPositive = (long?)attributes.GetValueOrDefault("detect_positive") ?? 1,
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.LeakyRelu)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.LeakyRelu(
                        name,
                        new Onnxify.LeakyReluInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Alpha = (float?)attributes.GetValueOrDefault("alpha"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Less)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Less(
                        name,
                        new Onnxify.LessInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.LessOrEqual)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.LessOrEqual(
                        name,
                        new Onnxify.LessOrEqualInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.Log)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Log(
                        name,
                        new Onnxify.LogInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.MatMul)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.MatMul(
                        name,
                        new Onnxify.MatMulInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Max)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Max(
                        name,
                        new Onnxify.MaxInputOutputOptions
                        {
                            Data0 = inputs.Skip(0).OfType<IOnnxGraphEdge>().ToArray(),
                            OutputMax = outputs[0] ?? throw new InvalidOperationException("Missing required output 'max'"),
                        }
                    );
                },
                [typeof(Onnxify.Min)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Min(
                        name,
                        new Onnxify.MinInputOutputOptions
                        {
                            Data0 = inputs.Skip(0).OfType<IOnnxGraphEdge>().ToArray(),
                            OutputMin = outputs[0] ?? throw new InvalidOperationException("Missing required output 'min'"),
                        }
                    );
                },
                [typeof(Onnxify.Mish)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Mish(
                        name,
                        new Onnxify.MishInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Mod)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Mod(
                        name,
                        new Onnxify.ModInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            Fmod = (long?)attributes.GetValueOrDefault("fmod"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.Mul)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Mul(
                        name,
                        new Onnxify.MulInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.Neg)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Neg(
                        name,
                        new Onnxify.NegInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Not)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Not(
                        name,
                        new Onnxify.NotInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Or)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Or(
                        name,
                        new Onnxify.OrInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.Pow)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Pow(
                        name,
                        new Onnxify.PowInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = inputs[1] ?? throw new InvalidOperationException("Missing required input 'Y'"),
                            Z = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Z'"),
                        }
                    );
                },
                [typeof(Onnxify.PRelu)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.PRelu(
                        name,
                        new Onnxify.PReluInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Slope = inputs[1] ?? throw new InvalidOperationException("Missing required input 'slope'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Reciprocal)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Reciprocal(
                        name,
                        new Onnxify.ReciprocalInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Relu)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Relu(
                        name,
                        new Onnxify.ReluInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Round)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Round(
                        name,
                        new Onnxify.RoundInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Selu)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Selu(
                        name,
                        new Onnxify.SeluInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Alpha = (float?)attributes.GetValueOrDefault("alpha"),
                            Gamma = (float?)attributes.GetValueOrDefault("gamma"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Sigmoid)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Sigmoid(
                        name,
                        new Onnxify.SigmoidInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Sign)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Sign(
                        name,
                        new Onnxify.SignInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Sin)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Sin(
                        name,
                        new Onnxify.SinInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Sinh)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Sinh(
                        name,
                        new Onnxify.SinhInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Softplus)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Softplus(
                        name,
                        new Onnxify.SoftplusInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Softsign)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Softsign(
                        name,
                        new Onnxify.SoftsignInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Split)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Split(
                        name,
                        new Onnxify.SplitInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            InputSplit = inputs.Count > 1 && !string.IsNullOrEmpty(inputs[1]?.Name) ? inputs[1] : null,
                            Axis = (long?)attributes.GetValueOrDefault("axis"),
                            NumOutputs = (long?)attributes.GetValueOrDefault("num_outputs"),
                            Out = outputs.Select(output => output ?? throw new InvalidOperationException("Missing required output 'outputs'")).ToArray(),
                        }
                    );
                },
                [typeof(Onnxify.Sqrt)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Sqrt(
                        name,
                        new Onnxify.SqrtInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Sub)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Sub(
                        name,
                        new Onnxify.SubInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.Swish)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Swish(
                        name,
                        new Onnxify.SwishInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Alpha = (float?)attributes.GetValueOrDefault("alpha"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Tan)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Tan(
                        name,
                        new Onnxify.TanInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Tanh)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Tanh(
                        name,
                        new Onnxify.TanhInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.ThresholdedRelu)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.ThresholdedRelu(
                        name,
                        new Onnxify.ThresholdedReluInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Alpha = (float?)attributes.GetValueOrDefault("alpha"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing required output 'Y'"),
                        }
                    );
                },
                [typeof(Onnxify.Where)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Where(
                        name,
                        new Onnxify.WhereInputOutputOptions
                        {
                            Condition = inputs[0] ?? throw new InvalidOperationException("Missing required input 'condition'"),
                            X = inputs[1] ?? throw new InvalidOperationException("Missing required input 'X'"),
                            Y = inputs[2] ?? throw new InvalidOperationException("Missing required input 'Y'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Transpose)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Transpose(
                        name,
                        new Onnxify.TransposeInputOutputOptions
                        {
                            Data = inputs[0] ?? throw new InvalidOperationException("Missing required input 'data'"),
                            Perm = attributes.TryGetValue("perm", out var permutation) ? (long[]?)permutation : null,
                            Transposed = outputs[0] ?? throw new InvalidOperationException("Missing required output 'transposed'"),
                        }
                    );
                },
                [typeof(Onnxify.ReduceSum)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.ReduceSum(name, new Onnxify.ReduceSumInputOutputOptions
                    {
                        Data = inputs[0] ?? throw new InvalidOperationException("Missing data"),
                        Axes = inputs.Count > 1 && !string.IsNullOrEmpty(inputs[1]?.Name) ? inputs[1] : null,
                        Keepdims = GetAttribute<long>(attributes, "keepdims") ?? 1L,
                        NoopWithEmptyAxes = GetAttribute<long>(attributes, "noop_with_empty_axes") ?? 0L,
                        Reduced = outputs[0] ?? throw new InvalidOperationException("Missing reduced output"),
                    });
                },
                [typeof(Onnxify.Reshape)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Reshape(
                        name,
                        new Onnxify.ReshapeInputOutputOptions
                        {
                            Data = inputs[0] ?? throw new InvalidOperationException("Missing required input 'data'"),
                            Shape = inputs[1] ?? throw new InvalidOperationException("Missing required input 'shape'"),
                            Allowzero = (long?)attributes.GetValueOrDefault("allowzero"),
                            Reshaped = outputs[0] ?? throw new InvalidOperationException("Missing required output 'reshaped'"),
                        }
                    );
                },
                [typeof(Onnxify.Unsqueeze)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    return new Onnxify.Unsqueeze(
                        name,
                        new Onnxify.UnsqueezeInputOutputOptions
                        {
                            Data = inputs[0] ?? throw new InvalidOperationException("Missing required input 'data'"),
                            Axes = inputs[1] ?? throw new InvalidOperationException("Missing required input 'axes'"),
                            Expanded = outputs[0] ?? throw new InvalidOperationException("Missing required output 'expanded'"),
                        }
                    );
                },
                [typeof(Onnxify.Expand)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    return new Onnxify.Expand(
                        name,
                        new Onnxify.ExpandInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Shape = inputs[1] ?? throw new InvalidOperationException("Missing required input 'shape'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Tile)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    return new Onnxify.Tile(
                        name,
                        new Onnxify.TileInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing required input 'input'"),
                            Repeats = inputs[1] ?? throw new InvalidOperationException("Missing required input 'repeats'"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Squeeze)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    return new Onnxify.Squeeze(
                        name,
                        new Onnxify.SqueezeInputOutputOptions
                        {
                            Data = inputs[0] ?? throw new InvalidOperationException("Missing required input 'data'"),
                            Axes = inputs[1],
                            Squeezed = outputs[0] ?? throw new InvalidOperationException("Missing required output 'squeezed'"),
                        }
                    );
                },
                [typeof(Onnxify.Slice)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    return new Onnxify.Slice(
                        name,
                        new Onnxify.SliceInputOutputOptions
                        {
                            Data = inputs[0] ?? throw new InvalidOperationException("Missing required input 'data'"),
                            Starts = inputs[1] ?? throw new InvalidOperationException("Missing required input 'starts'"),
                            Ends = inputs[2] ?? throw new InvalidOperationException("Missing required input 'ends'"),
                            Axes = inputs.Count > 3 ? inputs[3] : null,
                            Steps = inputs.Count > 4 ? inputs[4] : null,
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing required output 'output'"),
                        }
                    );
                },
                [typeof(Onnxify.Xor)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Xor(
                        name,
                        new Onnxify.XorInputOutputOptions
                        {
                            A = inputs[0] ?? throw new InvalidOperationException("Missing required input 'A'"),
                            B = inputs[1] ?? throw new InvalidOperationException("Missing required input 'B'"),
                            C = outputs[0] ?? throw new InvalidOperationException("Missing required output 'C'"),
                        }
                    );
                },
                [typeof(Onnxify.Gather)] = static (name, inputs, outputs, onnxAttributes) =>
                {
                    var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                    return new Onnxify.Gather(name, new Onnxify.GatherInputOutputOptions
                    {
                        Data = inputs[0] ?? throw new InvalidOperationException("Missing data"),
                        Indices = inputs[1] ?? throw new InvalidOperationException("Missing indices"),
                        Axis = (long?)attributes.GetValueOrDefault("axis"),
                        Output = outputs[0] ?? throw new InvalidOperationException("Missing output"),
                    });
                },
                [typeof(Onnxify.Identity)] = static (name, inputs, outputs, _) =>
                {
                    return new Onnxify.Identity(name, new Onnxify.IdentityInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing input"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing output"),
                        });
                    },
                    [typeof(Onnxify.LayerNormalization)] = static (name, inputs, outputs, onnxAttributes) =>
                    {
                        var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                        return new Onnxify.LayerNormalization(name, new Onnxify.LayerNormalizationInputOutputOptions
                        {
                            X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                            Scale = inputs[1] ?? throw new InvalidOperationException("Missing Scale"),
                            B = inputs.Count > 2 ? inputs[2] : null,
                            Axis = (long?)attributes.GetValueOrDefault("axis"),
                            Epsilon = (float?)attributes.GetValueOrDefault("epsilon"),
                            StashType = (long?)attributes.GetValueOrDefault("stash_type"),
                            Y = outputs[0] ?? throw new InvalidOperationException("Missing Y"),
                            Mean = outputs.Count > 1 ? outputs[1] : null,
                            InvStdDev = outputs.Count > 2 ? outputs[2] : null,
                        });
                    },
                    [typeof(Onnxify.Shape)] = static (name, inputs, outputs, onnxAttributes) =>
                    {
                        var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                        return new Onnxify.Shape(name, new Onnxify.ShapeInputOutputOptions
                        {
                            Data = inputs[0] ?? throw new InvalidOperationException("Missing data"),
                            Start = (long?)attributes.GetValueOrDefault("start"),
                            End = (long?)attributes.GetValueOrDefault("end"),
                            OutputShape = outputs[0] ?? throw new InvalidOperationException("Missing shape output"),
                        });
                    },
                    [typeof(Onnxify.Softmax)] = static (name, inputs, outputs, onnxAttributes) =>
                    {
                        var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                        return new Onnxify.Softmax(name, new Onnxify.SoftmaxInputOutputOptions
                        {
                            Input = inputs[0] ?? throw new InvalidOperationException("Missing input"),
                            Axis = (long?)attributes.GetValueOrDefault("axis"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing output"),
                        });
                    },
                    [typeof(Onnxify.Dropout)] = static (name, inputs, outputs, onnxAttributes) =>
                    {
                        var attributes = onnxAttributes.ToDictionary(attribute => attribute.Name, attribute => attribute.GetValue(), StringComparer.Ordinal);
                        return new Onnxify.Dropout(name, new Onnxify.DropoutInputOutputOptions
                        {
                            Data = inputs[0] ?? throw new InvalidOperationException("Missing data"),
                            Ratio = inputs.Count > 1 ? inputs[1] : null,
                            TrainingMode = inputs.Count > 2 ? inputs[2] : null,
                            Seed = (long?)attributes.GetValueOrDefault("seed"),
                            Output = outputs[0] ?? throw new InvalidOperationException("Missing output"),
                            Mask = outputs.Count > 1 ? outputs[1] : null,
                        });
                    },
                    [typeof(Onnxify.BitwiseAnd)] = static (name, inputs, outputs, _) =>
                    {
                        return new Onnxify.BitwiseAnd(name, new Onnxify.BitwiseAndInputOutputOptions
                    {
                        A = inputs[0] ?? throw new InvalidOperationException("Missing A"),
                        B = inputs[1] ?? throw new InvalidOperationException("Missing B"),
                        C = outputs[0] ?? throw new InvalidOperationException("Missing C"),
                    });
                },
                [typeof(Onnxify.BitwiseOr)] = static (name, inputs, outputs, _) =>
                {
                    return new Onnxify.BitwiseOr(name, new Onnxify.BitwiseOrInputOutputOptions
                    {
                        A = inputs[0] ?? throw new InvalidOperationException("Missing A"),
                        B = inputs[1] ?? throw new InvalidOperationException("Missing B"),
                        C = outputs[0] ?? throw new InvalidOperationException("Missing C"),
                    });
                },
                [typeof(Onnxify.BitwiseXor)] = static (name, inputs, outputs, _) =>
                {
                    return new Onnxify.BitwiseXor(name, new Onnxify.BitwiseXorInputOutputOptions
                    {
                        A = inputs[0] ?? throw new InvalidOperationException("Missing A"),
                        B = inputs[1] ?? throw new InvalidOperationException("Missing B"),
                        C = outputs[0] ?? throw new InvalidOperationException("Missing C"),
                    });
                },
                [typeof(Onnxify.BitwiseNot)] = static (name, inputs, outputs, _) =>
                {
                    return new Onnxify.BitwiseNot(name, new Onnxify.BitwiseNotInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        Y = outputs[0] ?? throw new InvalidOperationException("Missing Y"),
                    });
                },
                [typeof(Onnxify.BitShift)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.BitShift(name, new Onnxify.BitShiftInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        Y = inputs[1] ?? throw new InvalidOperationException("Missing Y"),
                        Z = outputs[0] ?? throw new InvalidOperationException("Missing Z"),
                        Direction = attributes.Single(static attribute => string.Equals(attribute.Name, "direction", StringComparison.Ordinal)).GetValue() as string
                            ?? throw new InvalidOperationException("Missing direction"),
                    });
                },
                [typeof(Onnxify.If)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.If(name, new Onnxify.IfInputOutputOptions
                    {
                        Cond = inputs[0] ?? throw new InvalidOperationException("Missing Cond"),
                        ElseBranch = attributes.Single(static attribute => string.Equals(attribute.Name, "else_branch", StringComparison.Ordinal)).GetValue() as OnnxGraph
                            ?? throw new InvalidOperationException("Missing else_branch"),
                        ThenBranch = attributes.Single(static attribute => string.Equals(attribute.Name, "then_branch", StringComparison.Ordinal)).GetValue() as OnnxGraph
                            ?? throw new InvalidOperationException("Missing then_branch"),
                        Out = outputs.Select(static output => output ?? throw new InvalidOperationException("Missing If output")).ToArray(),
                    });
                },
                [typeof(Onnxify.Loop)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.Loop(name, new Onnxify.LoopInputOutputOptions
                    {
                        M = inputs[0],
                        Cond = inputs[1],
                        VInitial = inputs.Skip(2).Select(static input => input ?? throw new InvalidOperationException("Missing loop-carried input")).ToArray(),
                        Body = attributes.Single(static attribute => string.Equals(attribute.Name, "body", StringComparison.Ordinal)).GetValue() as OnnxGraph
                            ?? throw new InvalidOperationException("Missing body"),
                        VFinalAndScanOutputs = outputs.Select(static output => output ?? throw new InvalidOperationException("Missing Loop output")).ToArray(),
                    });
                },
                [typeof(Onnxify.LSTM)] = static (name, inputs, outputs, attributes) =>
                {
                    IOnnxGraphEdge? GetInput(int index)
                    {
                        return inputs.Count > index ? inputs[index] : null;
                    }
                    IOnnxGraphEdge? GetOutput(int index)
                    {
                        return outputs.Count > index ? outputs[index] : null;
                    }
                    return new Onnxify.LSTM(name, new Onnxify.LSTMInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        W = inputs[1] ?? throw new InvalidOperationException("Missing W"),
                        R = inputs[2] ?? throw new InvalidOperationException("Missing R"),
                        B = GetInput(3),
                        SequenceLens = GetInput(4),
                        InitialH = GetInput(5),
                        InitialC = GetInput(6),
                        P = GetInput(7),
                        Y = GetOutput(0),
                        YH = GetOutput(1),
                        YC = GetOutput(2),
                        ActivationAlpha = GetReferenceAttribute<float[]>(attributes, "activation_alpha"),
                        ActivationBeta = GetReferenceAttribute<float[]>(attributes, "activation_beta"),
                        Activations = GetReferenceAttribute<string[]>(attributes, "activations"),
                        Clip = GetAttribute<float>(attributes, "clip"),
                        Direction = GetReferenceAttribute<string>(attributes, "direction"),
                        HiddenSize = GetAttribute<long>(attributes, "hidden_size"),
                        InputForget = GetAttribute<long>(attributes, "input_forget"),
                        Layout = GetAttribute<long>(attributes, "layout"),
                    });
                },
                [typeof(Onnxify.QuantizeLinear)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.QuantizeLinear(name, new Onnxify.QuantizeLinearInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        YScale = inputs[1] ?? throw new InvalidOperationException("Missing YScale"),
                        YZeroPoint = inputs.Count > 2 ? inputs[2] : null,
                        Y = outputs[0] ?? throw new InvalidOperationException("Missing Y"),
                        Axis = GetAttribute<long>(attributes, "axis"),
                        BlockSize = GetAttribute<long>(attributes, "block_size"),
                        OutputDtype = GetAttribute<long>(attributes, "output_dtype"),
                        Precision = GetAttribute<long>(attributes, "precision"),
                        Saturate = GetAttribute<long>(attributes, "saturate"),
                    });
                },
                [typeof(Onnxify.DequantizeLinear)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.DequantizeLinear(name, new Onnxify.DequantizeLinearInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        XScale = inputs[1] ?? throw new InvalidOperationException("Missing XScale"),
                        XZeroPoint = inputs.Count > 2 ? inputs[2] : null,
                        Y = outputs[0] ?? throw new InvalidOperationException("Missing Y"),
                        Axis = GetAttribute<long>(attributes, "axis"),
                        BlockSize = GetAttribute<long>(attributes, "block_size"),
                        OutputDtype = GetAttribute<long>(attributes, "output_dtype"),
                    });
                },
                [typeof(Onnxify.LRN)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.LRN(name, new Onnxify.LRNInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        Alpha = GetAttribute<float>(attributes, "alpha"),
                        Beta = GetAttribute<float>(attributes, "beta"),
                        Bias = GetAttribute<float>(attributes, "bias"),
                        Size = GetAttribute<long>(attributes, "size") ?? 5L,
                        Y = outputs[0] ?? throw new InvalidOperationException("Missing Y"),
                    });
                },
                [typeof(Onnxify.MaxPool)] = static (name, inputs, outputs, attributes) =>
                {
                    return new Onnxify.MaxPool(name, new Onnxify.MaxPoolInputOutputOptions
                    {
                        X = inputs[0] ?? throw new InvalidOperationException("Missing X"),
                        AutoPad = GetReferenceAttribute<string>(attributes, "auto_pad"),
                        CeilMode = GetAttribute<long>(attributes, "ceil_mode"),
                        Dilations = GetReferenceAttribute<long[]>(attributes, "dilations"),
                        KernelShape = GetReferenceAttribute<long[]>(attributes, "kernel_shape") ?? [1L, 1L],
                        Pads = GetReferenceAttribute<long[]>(attributes, "pads"),
                        StorageOrder = GetAttribute<long>(attributes, "storage_order"),
                        Strides = GetReferenceAttribute<long[]>(attributes, "strides"),
                        Y = outputs[0] ?? throw new InvalidOperationException("Missing Y"),
                        Indices = outputs.Count > 1 ? outputs[1] : null,
                    });
                },
                [typeof(Onnxify.Constant)] = static (name, _, outputs, attributes) =>
                {
                    return new Onnxify.Constant(name, new Onnxify.ConstantInputOutputOptions
                    {
                        SparseValue = GetReferenceAttribute<OnnxSparseTensor>(attributes, "sparse_value"),
                        Value = GetReferenceAttribute<OnnxTensor>(attributes, "value"),
                        ValueFloat = GetAttribute<float>(attributes, "value_float"),
                        ValueFloats = GetReferenceAttribute<float[]>(attributes, "value_floats"),
                        ValueInt = GetAttribute<long>(attributes, "value_int"),
                        ValueInts = GetReferenceAttribute<long[]>(attributes, "value_ints"),
                        ValueString = GetReferenceAttribute<string>(attributes, "value_string"),
                        ValueStrings = GetReferenceAttribute<string[]>(attributes, "value_strings"),
                        Output = outputs[0] ?? throw new InvalidOperationException("Missing output"),
                    });
                },
            };

        public static TNode Create<TNode>(
            string name,
            IReadOnlyList<IOnnxGraphEdge?> inputs,
            IReadOnlyList<IOnnxGraphEdge?> outputs,
            IReadOnlyList<OnnxAttribute> onnxAttributes
        ) where TNode : OnnxNode
        {
            if (typeof(TNode) == typeof(OnnxNode))
            {
                throw new InvalidOperationException("The typed ONNX node factory cannot create the generic OnnxNode type.");
            }

            if (!_factories.TryGetValue(typeof(TNode), out var factory))
            {
                throw new InvalidOperationException($"No generated ONNX factory is registered for node type '{typeof(TNode).FullName}'.");
            }

            return factory(name, inputs, outputs, onnxAttributes) is TNode node
                ? node
                : throw new InvalidOperationException($"Generated factory returned an unexpected node type for '{typeof(TNode).FullName}'.");
        }

        private static T? GetAttribute<T>(IReadOnlyList<OnnxAttribute> attributes, string name) where T : struct
        {
            var attribute = attributes.SingleOrDefault(attribute => string.Equals(attribute.Name, name, StringComparison.Ordinal));
            return attribute?.GetValue() is T value ? value : null;
        }

        private static T? GetReferenceAttribute<T>(IReadOnlyList<OnnxAttribute> attributes, string name) where T : class
        {
            var attribute = attributes.SingleOrDefault(attribute => string.Equals(attribute.Name, name, StringComparison.Ordinal));
            return attribute?.GetValue() as T;
        }
    }
}

