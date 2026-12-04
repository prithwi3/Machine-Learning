function [ObjValue] = FeatureSelectionObjective( ...
    SelectedFeatures, Data, WeightTrain, NumExecutions)
% FeatureSelectionObjective
% Calculates the average weighted ANN training and validation/test MSE.
%
% SelectedFeatures: Binary vector indicating selected features
% Data.Input:       Features-by-observations matrix
% Data.Output:      Output values
% WeightTrain:      Weight assigned to training MSE (0 to 1)
% NumExecutions:    Number of ANN executions to average
%
% Objective:
%   WeightTrain * Training MSE ...
%   + (1 - WeightTrain) * Combined Validation/Test MSE

    %% Validate inputs

    if ~isnumeric(WeightTrain) || ~isscalar(WeightTrain) || ...
            ~isfinite(WeightTrain) || ...
            WeightTrain < 0 || WeightTrain > 1
        error('WeightTrain must be a finite scalar between 0 and 1.');
    end

    if ~isnumeric(NumExecutions) || ~isscalar(NumExecutions) || ...
            ~isfinite(NumExecutions) || NumExecutions < 1 || ...
            NumExecutions ~= floor(NumExecutions)
        error('NumExecutions must be a positive integer.');
    end

    if ~isstruct(Data) || ~isfield(Data, 'Input') || ...
            ~isfield(Data, 'Output')
        error('Data must contain Input and Output fields.');
    end

    if size(Data.Input, 2) ~= numel(Data.Output)
        error('Input observations must match the number of outputs.');
    end

    %% Identify selected features

    S = find(SelectedFeatures ~= 0);

    % Return a penalty if no features are selected.
    if isempty(S)
        ObjValue = 1e10;
        return;
    end

    if any(S > size(Data.Input, 1))
        error('SelectedFeatures contains invalid feature indices.');
    end

    InputSelected = Data.Input(S, :);
    Outputs = Data.Output;

    %% Evaluate ANN repeatedly

    WeightTest = 1 - WeightTrain;
    Error = nan(1, NumExecutions);

    for i = 1:NumExecutions

        try
            Results = TrainMyANN(InputSelected, Outputs);

            TrainPerf = Results.TrainData.Perf;
            TestPerf = Results.TestData.Perf;

            % Store only finite, valid objective values.
            if isscalar(TrainPerf) && isscalar(TestPerf) && ...
                    isfinite(TrainPerf) && isfinite(TestPerf) && ...
                    TrainPerf >= 0 && TestPerf >= 0

                Error(i) = WeightTrain * TrainPerf ...
                         + WeightTest * TestPerf;
            end

        catch
            % Treat failed ANN executions as invalid.
            Error(i) = NaN;
        end
    end

    %% Calculate final objective

    ValidErrors = Error(isfinite(Error));

    if isempty(ValidErrors)
        ObjValue = 1e10;
    else
        ObjValue = mean(ValidErrors);

        % Penalize the objective if any ANN execution failed.
        if length(ValidErrors) < NumExecutions
            ObjValue = ObjValue + ...
                1e6 * (NumExecutions - length(ValidErrors));
        end
    end

    if ~isfinite(ObjValue)
        ObjValue = 1e10;
    end
end


function [Results] = TrainMyANN(Inputs, Outputs)
% TrainMyANN
% Trains a feedforward neural network for regression.
% Records training MSE and combined validation/test MSE.

    %% Validate data

    if isempty(Inputs) || isempty(Outputs)
        error('ANN inputs and outputs must not be empty.');
    end

    if any(~isfinite(Inputs(:))) || any(~isfinite(Outputs(:)))
        error('ANN inputs and outputs must contain finite values.');
    end

    %% Create and configure network

    trainFcn = 'trainlm';
    hiddenLayerSize = 10;

    net = fitnet(hiddenLayerSize, trainFcn);

    net.input.processFcns = ...
        {'removeconstantrows', 'mapminmax'};

    net.output.processFcns = ...
        {'removeconstantrows', 'mapminmax'};

    net.divideFcn = 'dividerand';
    net.divideMode = 'sample';

    net.divideParam.trainRatio = 0.70;
    net.divideParam.valRatio = 0.15;
    net.divideParam.testRatio = 0.15;

    net.performFcn = 'mse';

    % Disable training window and plots.
    net.trainParam.showWindow = false;
    net.plotFcns = {};

    %% Train network

    [net, tr] = train(net, Inputs, Outputs);

    %% Calculate predictions

    Yhat = net(Inputs);

    %% Training performance

    TrainIndices = tr.trainInd;

    if isempty(TrainIndices)
        TrainPerf = Inf;
    else
        TrainOutputs = Outputs(:, TrainIndices);
        TrainPredictions = Yhat(:, TrainIndices);

        TrainPerf = perform(net, TrainOutputs, TrainPredictions);
    end

    %% Combined validation/test performance

    ValidationTestIndices = [tr.valInd, tr.testInd];

    if isempty(ValidationTestIndices)
        TestPerf = Inf;
    else
        ValidationTestOutputs = Outputs(:, ValidationTestIndices);
        ValidationTestPredictions = Yhat(:, ValidationTestIndices);

        TestPerf = perform( ...
            net, ValidationTestOutputs, ValidationTestPredictions);
    end

    %% Return results

    Results.TrainData.Perf = TrainPerf;
    Results.TrainData.Indices = TrainIndices;

    Results.TestData.Perf = TestPerf;
    Results.TestData.Indices = ValidationTestIndices;

    Results.Yhat = Yhat;
    Results.net = net;
end