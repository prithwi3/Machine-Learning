function [BestSolution, BestObj, RunTime, BestObjValues] = GA_Run(...
    MaxIter, NumPop, pcrossover, pmutation, SelectionMethod)

%% Create Problem
[~, ObjectiveFunction, numVar, VarMin, VarMax] = ...
    CreateProblem_NoPlot('Function 2');

VarSize = [1 numVar];

%% GA Parameters
gamma = 0.05;
mu = 0.02;
beta = 8;
TournamentSize = 4;

% Number of offspring
ncrossover = 2*round(pcrossover*NumPop/2);

% Number of mutants
nmutation = round(pmutation*NumPop);

%% Initialize Population
empty_solutions.Solution = [];
empty_solutions.ObjValue = [];

Pop = repmat(empty_solutions, NumPop, 1);

for i = 1:NumPop

    % Create random solution
    Pop(i).Solution = unifrnd(VarMin, VarMax, VarSize);

    % Evaluate solution
    Pop(i).ObjValue = ObjectiveFunction(Pop(i).Solution);

end

%% Sort Initial Population
ObjValues = [Pop.ObjValue];

[ObjValues, SortOrder] = sort(ObjValues);

Pop = Pop(SortOrder);

%% Genetic Algorithm Main Loop
BestObjValues = zeros(MaxIter,1);

tic

for iteration = 1:MaxIter

    %% Selection Probabilities

    WorstObjValue = max(ObjValues);

    P = exp(-beta*ObjValues/WorstObjValue);

    P = P/sum(P);


    %% Crossover

    popc = repmat(empty_solutions, ncrossover/2, 2);

    for i = 1:ncrossover/2

        % Select parents

        if strcmp(SelectionMethod,'RWS')

            i1 = RouletteWheelSelection(P);
            i2 = RouletteWheelSelection(P);

        elseif strcmp(SelectionMethod,'RS')

            i1 = randi([1 NumPop]);
            i2 = randi([1 NumPop]);

        elseif strcmp(SelectionMethod,'TS')

            i1 = TournamentSelection(Pop,TournamentSize);
            i2 = TournamentSelection(Pop,TournamentSize);

        end


        % Get parents

        p1 = Pop(i1);
        p2 = Pop(i2);


        % Arithmetic Crossover

        [popc(i,1).Solution,popc(i,2).Solution] = ...
            ArithmeticCrossover(p1.Solution,p2.Solution,...
            gamma,VarMin,VarMax);


        % Evaluate offspring

        popc(i,1).ObjValue = ...
            ObjectiveFunction(popc(i,1).Solution);

        popc(i,2).ObjValue = ...
            ObjectiveFunction(popc(i,2).Solution);

    end

    popc = popc(:);


    %% Mutation

    popm = repmat(empty_solutions,nmutation,1);

    for i = 1:nmutation

        % Select parent randomly

        i1 = randi([1 NumPop]);

        p = Pop(i1);


        % Mutation

        popm(i).Solution = ...
            Mutation(p.Solution,mu,VarMin,VarMax);


        % Evaluate mutant

        popm(i).ObjValue = ...
            ObjectiveFunction(popm(i).Solution);

    end


    %% Merge Population

    Pop = [Pop; popc; popm];


    %% Sort Population

    ObjValues = [Pop.ObjValue];

    [ObjValues,SortOrder] = sort(ObjValues);

    Pop = Pop(SortOrder);


    %% Keep Best Individuals

    Pop = Pop(1:NumPop);

    ObjValues = ObjValues(1:NumPop);


    %% Store Best Solution

    BestObjValues(iteration) = Pop(1).ObjValue;

end

RunTime = toc;


%% Final Result

BestSolution = Pop(1);

BestObj = BestSolution.ObjValue;

end