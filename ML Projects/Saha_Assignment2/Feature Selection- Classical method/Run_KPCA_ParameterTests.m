
%% Question 3: KPCA Kernel Parameter Experiments

clc;
close all;

%% Settings
Data = LoadData('BodyFat');

dValues = 1:5;

% Two additional kernels and parameter values to compare
KernelTypes = {'Polynomial', 'Laplacian'};
ParameterValues = {
    [1 2 3], ...       % Polynomial degree
    [0.5 1 2] ...      % Laplacian width
};

% Use 20 ANN executions per setting to keep this experiment manageable.
% The assignment's main Section 7 uses 50 executions.
WeightTrain = 0.5;
NumExecutions = 20;

NumRows = numel(KernelTypes) * ...
          numel(ParameterValues{1}) * numel(dValues);

ResultsTable = table('Size', [NumRows 5], ...
    'VariableTypes', {'string','double','double','double','double'}, ...
    'VariableNames', {'Kernel','Parameter','d','WeightedANN_MSE','Runtime_sec'});

row = 0;

%% Run the parameter experiments
for k = 1:numel(KernelTypes)

    Kernel.Type = KernelTypes{k};
    params = ParameterValues{k};

    for p = 1:numel(params)

        Kernel.Parameter = params(p);

        fprintf('\nKernel: %s, parameter = %g\n', ...
            Kernel.Type, Kernel.Parameter);

        % Compute the KPCA mapping once, up to 5 components
        tKernel = tic;
        MappedData = KernelPCA_Incomplete(Data.Input', Kernel, max(dValues));

        % Ensure dimensions are features/components x observations
        if size(MappedData, 2) == size(Data.Input, 2)
            % Expected orientation: d x observations
        elseif size(MappedData, 1) == size(Data.Input, 2)
            MappedData = MappedData';
        else
            error(['Unexpected KPCA output size: %d x %d. ' ...
                   'Check KernelPCA_Incomplete.m.'], ...
                   size(MappedData,1), size(MappedData,2));
        end

        if size(MappedData,1) < max(dValues)
            error('KPCA returned fewer than 5 components for %s.', ...
                Kernel.Type);
        end

        kpcaRuntime = toc(tKernel);

        for d = dValues

            % Build a copy of Data with the first d kernel components
            Data_KPCA = Data;
            Data_KPCA.Input = MappedData(1:d, :);
            Data_KPCA.NumFeatures = d;

            Selected = ones(1,d);

            % Evaluate ANN objective; do not rerun other methods
            tANN = tic;
            mseValue = FeatureSelectionObjective( ...
                Selected, Data_KPCA, WeightTrain, NumExecutions);
            annRuntime = toc(tANN);

            row = row + 1;
            ResultsTable.Kernel(row) = string(Kernel.Type);
            ResultsTable.Parameter(row) = Kernel.Parameter;
            ResultsTable.d(row) = d;
            ResultsTable.WeightedANN_MSE(row) = mseValue;
            ResultsTable.Runtime_sec(row) = kpcaRuntime + annRuntime;

            fprintf('  d=%d | weighted ANN MSE=%.6f | time=%.2f sec\n', ...
                d, mseValue, ResultsTable.Runtime_sec(row));

            % Save progress after every completed setting
            save('Assignment2_KPCA_ParameterTests_Progress.mat', ...
                'ResultsTable', 'row');
            writetable(ResultsTable(1:row,:), ...
                'Assignment2_KPCA_ParameterTests_Progress.csv');
        end
    end
end

%% Save final parameter-test results
save('Assignment2_KPCA_ParameterTests.mat', ...
    'ResultsTable', 'KernelTypes', 'ParameterValues', ...
    'dValues', 'WeightTrain', 'NumExecutions');

writetable(ResultsTable, 'Assignment2_KPCA_ParameterTests.csv');

fprintf('\nAll KPCA parameter experiments completed.\n');
fprintf('Saved:\n');
fprintf('  Assignment2_KPCA_ParameterTests.mat\n');
fprintf('  Assignment2_KPCA_ParameterTests.csv\n');