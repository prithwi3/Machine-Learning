
%% Reference
% This code was adapted from the Yarpiz NSGA-III implementation.
% Modified for MECE 788: Applied Computational Intelligence for Engineering,
% University of Alberta, Winter 2021.

%% Initialization and Problem Creation
clc;
clear;
close all;

% Select dataset
Dataset_Name = 'BodyFat';

% Load dataset
Data = LoadData(Dataset_Name);

% Number of decision variables
NumVar = Data.NumFeatures;
VarSize = [1 NumVar];

% Number of objective functions
NumObjective = 2;

% Weight for training error
WeightTrain = 0.5;

% Number of ANN evaluations per candidate solution
NumExecutions = 10;

% Create objective function
Objectives = @(SelectedFeatures) FeatureSelectionObjective( ...
    SelectedFeatures, Data, WeightTrain, NumExecutions);

%% Define NSGA-II Parameters
MaxIter = 15;
NumPop = 10;

% Crossover percentage
pcrossover = 0.7;
ncrossover = 2 * round(pcrossover * NumPop / 2);

% Mutation percentage
pmutation = 0.4;
nmutation = round(pmutation * NumPop);

% Mutation rate
mu = 0.02;

%% Initialize NSGA-II
empty_solutions.Solution = [];
empty_solutions.ObjValue = [];
empty_solutions.ExtraInfo = [];
empty_solutions.Rank = [];
empty_solutions.DominationSet = [];
empty_solutions.DominatedCount = [];
empty_solutions.CrowdingDistance = [];

Pop = repmat(empty_solutions, NumPop, 1);

% Create random initial population
for i = 1:NumPop

    % Include all features in the first solution
    if i == 1
        Pop(i).Solution = ones(VarSize);
    else
        Pop(i).Solution = randi([0 1], VarSize);
    end

    % Evaluate initial solution
    [Pop(i).ObjValue, Pop(i).ExtraInfo] = ...
        Objectives(Pop(i).Solution);
end

% Non-dominated sorting
[Pop, F] = NonDominatedSorting(Pop);

% Calculate crowding distance
Pop = CalculateCrowdingDistance(Pop, F);

% Sort population
[Pop, F] = SortPopulation(Pop);

%% NSGA-II Main Loop
tic;

for iteration = 1:MaxIter

    %% Apply Crossover Operator
    Popc = repmat(empty_solutions, ncrossover/2, 2);

    for i = 1:ncrossover/2

        % Select parents randomly
        i1 = randi([1 NumPop]);
        i2 = randi([1 NumPop]);

        p1 = Pop(i1);
        p2 = Pop(i2);

        % Apply crossover
        [Popc(i,1).Solution, Popc(i,2).Solution] = ...
            BinaryCrossover_Incomplete(p1.Solution, p2.Solution);

        % Evaluate offspring
        [Popc(i,1).ObjValue, Popc(i,1).ExtraInfo] = ...
            Objectives(Popc(i,1).Solution);

        [Popc(i,2).ObjValue, Popc(i,2).ExtraInfo] = ...
            Objectives(Popc(i,2).Solution);
    end

    Popc = Popc(:);

    %% Apply Mutation Operator
    Popm = repmat(empty_solutions, nmutation, 1);

    for i = 1:nmutation

        % Select parent randomly
        i1 = randi([1 NumPop]);
        p = Pop(i1);

        % Apply binary mutation
        Popm(i).Solution = Mutation_Incomplete(p.Solution, mu);

        % Evaluate mutant
        [Popm(i).ObjValue, Popm(i).ExtraInfo] = ...
            Objectives(Popm(i).Solution);
    end

    %% Merge Parent and Offspring Populations
    Pop = [Pop; Popc; Popm];

    % Non-dominated sorting before truncation
    [Pop, F] = NonDominatedSorting(Pop);

    % Calculate crowding distance
    Pop = CalculateCrowdingDistance(Pop, F);

    % Sort population
    [Pop, ~] = SortPopulation(Pop);

    % Keep the best NumPop solutions
    Pop = Pop(1:NumPop);

    % Recalculate fronts after truncation
    [Pop, F] = NonDominatedSorting(Pop);
    Pop = CalculateCrowdingDistance(Pop, F);
    [Pop, F] = SortPopulation(Pop);

    %% Record Current Pareto Front
    F1 = Pop(F{1});
    F1 = FindUniqueSolutions(F1);

    % Display iteration information
    fprintf('Iteration %d of %d completed.\n', iteration, MaxIter);

    % Plot current Pareto front
    figure(1);
    PlotObjectives(F1);
    drawnow;
end

%% Record Total Runtime
NSGAIIRuntime = toc;

fprintf('\nTotal NSGA-II runtime: %.2f seconds\n', NSGAIIRuntime);

%% Save Final NSGA-II Results

% Extract the final non-dominated front
FinalFront = Pop(F{1});
FinalFront = FindUniqueSolutions(FinalFront);

% Prepare result arrays
NumSolutions = numel(FinalFront);

SelectedFeatures = cell(NumSolutions, 1);
NumSelectedFeatures = zeros(NumSolutions, 1);
ANN_Error = zeros(NumSolutions, 1);

for i = 1:NumSolutions

    % Indices of selected features
    SelectedFeatures{i} = find(FinalFront(i).Solution == 1);

    % Number of selected features
    NumSelectedFeatures(i) = sum(FinalFront(i).Solution);

    % Weighted ANN error (second objective)
    ANN_Error(i) = FinalFront(i).ObjValue(2);
end

% Create result table
ParetoResults = table( ...
    NumSelectedFeatures, ANN_Error, SelectedFeatures);

% Display final Pareto-front results
disp(' ');
disp('Final NSGA-II Pareto-front results:');
disp(ParetoResults);

% Save results in the current MATLAB folder
save('NSGAII_BodyFat_Results.mat', ...
    'Pop', 'F', 'FinalFront', 'ParetoResults', 'NSGAIIRuntime');

writetable(ParetoResults, 'NSGAII_BodyFat_ParetoResults.csv');

%% Plot and Save Final Pareto Front
figure;
scatter(NumSelectedFeatures, ANN_Error, 70, 'filled');

xlabel('Number of Selected Features');
ylabel('Weighted ANN Error (MSE)');
title('NSGA-II Pareto Front - Body Fat Dataset');

grid on;
saveas(gcf, 'NSGAII_BodyFat_ParetoFront.png');

fprintf('\nResults saved successfully:\n');
fprintf('1. NSGAII_BodyFat_Results.mat\n');
fprintf('2. NSGAII_BodyFat_ParetoResults.csv\n');
fprintf('3. NSGAII_BodyFat_ParetoFront.png\n');
