function [BestSolution, BestObj, RunTime, BestObjValues] = GA_Run_Q2(...
    MaxIter, NumPop, pcrossover, pmutation, CrossoverMethod)

%% Create Problem

[~, ObjectiveFunction, numVar, VarMin, VarMax] = ...
    CreateProblem_NoPlot('Function 2');

VarSize = [1 numVar];


%% GA Parameters

gamma = 0.05;
mu = 0.02;
beta = 8;


%% Number of Offspring and Mutants

ncrossover = 2*round(pcrossover*NumPop/2);
nmutation = round(pmutation*NumPop);


%% Initialize Population

empty_solutions.Solution = [];
empty_solutions.ObjValue = [];

Pop = repmat(empty_solutions, NumPop, 1);

for i = 1:NumPop

    Pop(i).Solution = unifrnd(VarMin, VarMax, VarSize);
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

    if WorstObjValue == 0
        P = ones(NumPop,1)/NumPop;
    else
        P = exp(-beta*ObjValues/WorstObjValue);
        P = P/sum(P);
    end


    %% Crossover

    popc = repmat(empty_solutions, ncrossover/2, 2);

    for i = 1:ncrossover/2


        %% Heuristic Crossover

        if strcmp(CrossoverMethod,'Heuristic')

            % Select four parents using Roulette Wheel Selection

            i1 = RouletteWheelSelection(P);
            i2 = RouletteWheelSelection(P);
            i3 = RouletteWheelSelection(P);
            i4 = RouletteWheelSelection(P);


            % Make sure indices are valid

            i1 = max(1,min(NumPop,round(i1)));
            i2 = max(1,min(NumPop,round(i2)));
            i3 = max(1,min(NumPop,round(i3)));
            i4 = max(1,min(NumPop,round(i4)));


            % Get parent solutions directly

            parent1 = Pop(i1).Solution;
            parent2 = Pop(i2).Solution;
            parent3 = Pop(i3).Solution;
            parent4 = Pop(i4).Solution;


            % Make each parent a row vector

            parent1 = parent1(:)';
            parent2 = parent2(:)';
            parent3 = parent3(:)';
            parent4 = parent4(:)';


            % Put four parents together

            parents = [
                parent1
                parent2
                parent3
                parent4
            ];


            % Get objective values

            obj = [
                Pop(i1).ObjValue
                Pop(i2).ObjValue
                Pop(i3).ObjValue
                Pop(i4).ObjValue
            ];


            % Heuristic Crossover

            [Offspring1, Offspring2] = ...
                HeuristicCrossover(...
                parents,...
                obj,...
                VarMin,...
                VarMax);


            % Make offspring row vectors

            Offspring1 = Offspring1(:)';
            Offspring2 = Offspring2(:)';


            % Store offspring

            popc(i,1).Solution = Offspring1;
            popc(i,2).Solution = Offspring2;


        %% Arithmetic or New Crossover

        else

            % Select two parents

            i1 = RouletteWheelSelection(P);
            i2 = RouletteWheelSelection(P);


            % Make sure indices are valid

            i1 = max(1,min(NumPop,round(i1)));
            i2 = max(1,min(NumPop,round(i2)));


            % Get parent solutions

            parent1 = Pop(i1).Solution;
            parent2 = Pop(i2).Solution;


            % Make parents row vectors

            parent1 = parent1(:)';
            parent2 = parent2(:)';


            %% Arithmetic Crossover

            if strcmp(CrossoverMethod,'Arithmetic')

                [Offspring1, Offspring2] = ...
                    ArithmeticCrossover(...
                    parent1,...
                    parent2,...
                    gamma,...
                    VarMin,...
                    VarMax);


            %% New Crossover

            elseif strcmp(CrossoverMethod,'New')

                [Offspring1, Offspring2] = ...
                    NewCrossover(...
                    parent1,...
                    parent2,...
                    VarMin,...
                    VarMax);

            end


            % Make offspring row vectors

            Offspring1 = Offspring1(:)';
            Offspring2 = Offspring2(:)';


            % Store offspring

            popc(i,1).Solution = Offspring1;
            popc(i,2).Solution = Offspring2;

        end


        %% Evaluate Offspring

        popc(i,1).ObjValue = ...
            ObjectiveFunction(popc(i,1).Solution);

        popc(i,2).ObjValue = ...
            ObjectiveFunction(popc(i,2).Solution);

    end


    %% Convert Offspring to Column Vector

    popc = popc(:);


    %% Mutation

    popm = repmat(empty_solutions,nmutation,1);

    for i = 1:nmutation

        % Select parent randomly

        i1 = randi(NumPop);

        p = Pop(i1);


        % Mutation

        popm(i).Solution = ...
            Mutation(...
            p.Solution,...
            mu,...
            VarMin,...
            VarMax);


        % Make mutant a row vector

        popm(i).Solution = popm(i).Solution(:)';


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


%% Runtime

RunTime = toc;


%% Final Result

BestSolution = Pop(1);

BestObj = BestSolution.ObjValue;

end