function [y_pred] = TCAA(m, beta, lambda,  gt, Xs, anchors)
    %written by tc. 2025.9.28
    rng(2025,'twister');    
    %% paras -----------------------
    r = 3;
    T = 30;
    is_knn = 1;
    
    V = length(Xs);
    Ktrue = length(unique(gt));
    
    if (r > Ktrue)
        r = Ktrue;
    end
    alpha =ones(1 ,V ) / V;    
    
    Zs = cell(1,V);
    As = cell(1,V);
    Qs = cell(1,V);
    
    for v=1:V
        Zs{v} = build_anchor_graph(Xs{v}, anchors{v}, r, is_knn);  % n x m, row-stochastic; Xs:n * d; anchors:m * d
        As{v} = norm_adj_from_Z(Zs{v});                    % m x m
        Qs{v} = topk_eigvecs(As{v}, Ktrue);               % m x Ktrue
    end
    
    %% ----------------------- Init S, U, Y, H -----------------------
    n = size(Zs{1},1);
    % Init S: consensus average
    S = zeros(n,m);
    for v=1:V
        S = S + Zs{v};
    end
    S = S / V;
    
    % Init U: consensus spectral basis (orthonormal)
    M0 = zeros(m,Ktrue);
    for v=1:V
        M0 = M0 + Qs{v};
    end
    M0 = M0 / V;
    [Uu,~,Uv] = svd(M0,'econ');
    U = Uu*Uv.';
    
    % Init Y:
    Y = zeros(n,Ktrue);
    % idx = randi(Ktrue, n, 1);
    % for i=1:n
    %     Y(i, idx(i)) = 1;
    % end
    for i = 1:n
        col = mod(i-1, Ktrue) + 1;
        Y(i, col) = 1;
    end
    
    % Init H: 
    H = update_H(Y, S);
    
    %% -----------------------  optimization -----------------------
    Ps   = cell(1,V);
    objs = zeros(T,1);
    for t=1:T
        % ---- Step-1: Update P^(v) (Hungarian on content + spectral) ----
    
        for v=1:V
            Cc = content_cost(Zs{v}, S);    % m x m
            Cs = rowsq_cost(Qs{v}, U);      % m x m
            C  = max(Cc + beta*Cs, 0);
            Ps{v} = hungarian_from_cost(C);
        end
    
        % ---- Step-2: Update S (average aligned Z) ----
        sumAlpha2 = 0;
        S_new = zeros(n,m);
        S_sum = zeros(n,m);
        for v=1:V
            a2 = alpha(v)^2 ;
            sumAlpha2 = sumAlpha2 + a2 ;
            S_sum = S_sum + a2 * Zs{v} * Ps{v};
        end
        S_new = ( S_sum + lambda * (Y * H') ) / (sumAlpha2 + lambda);
        S_new = project_rows_to_simplex(S_new);
    
    
        % ---- Step-3: Update Q (Procrustes on spectral signatures) ----
        M = zeros(m,Ktrue);
        for v=1:V
            a2 = alpha(v)^2 ;
            M = M + a2 * Ps{v}' * Qs{v};
        end
        M = M / sumAlpha2;
        [Uu,~,Uv] = svd(M,'econ');
        U_new = Uu*Uv.';
    
        % ---- Step-4: Update H (closed-form)----
        H_new = update_H(Y, S_new);
    
    
        % ---- Step-5: Update Y by nearest prototype ----
        Y_new = update_Y(S_new, H_new);   % no kmeans call
    
    
        % ---- Step-6: update alpha----
        cost12 = cell(1,V);
        for v=1:V
            cost12{v} = norm(Zs{v} * Ps{v} - S_new, 'fro')^2 ...
                + beta * norm(Ps{v}' * Qs{v} - U_new, 'fro')^2;
        end
    
        sumcost = 0;
        for v=1:V
            sumcost = sumcost + 1 / cost12{v};
        end
    
        for v=1:V
            alpha(v) = (1 / cost12{v}) / sumcost;
        end
    
        % ---- Object vealue-------
        obj = 0;
        %      tic;
        for v=1:V
            obj = obj + alpha(v)^2 * cost12{v};
        end
    
        obj = obj + lambda * norm(S_new - Y_new * H_new', 'fro')^2;
        objs(t) = obj;
    
        S = S_new;
        U = U_new;
        Y = Y_new;
        H = H_new;
    
        % ---- clustering result-------
        [~, y_pred] = max(Y, [], 2);
    
        %strobj = sprintf('Iter %02d  %s| Obj=%.6f | tri-err=%.6f |  %s\n',t,  GetTimeStrForLog(), obj, norm(S - Y*H.', 'fro')^2, str2);
        %fprintf(strobj);
    
        if ((t >1 && abs(objs(t) - objs(t -1)) / objs(t -1) < 0.0001 )|| t == T)
            break;
        end
    
    end
end


%% ======================= Local functions =======================
function Xproj = project_rows_to_simplex(X)
	% project to {x>=0, sum x = 1}
	[n,m] = size(X);
	Xproj = zeros(n,m);
	for i=1:n
		x = X(i,:);
		[xs,~] = sort(x,'descend');
		css = cumsum(xs);
		rho = find(xs - (css - 1)./(1:numel(xs)) > 0, 1, 'last');
		theta = (css(rho) - 1) / rho;
		y = max(x - theta, 0);
		Xproj(i,:) = y / max(sum(y), eps);
	end
end

function H = update_H(Y, S)       
	% Closed-form: H^T = (Y^T Y)^{-1} Y^T S  => H = S^T Y (Y^T Y)^{-1}
	G = Y' * Y + 1e-8 * eye(size(Y,2));   % K x K
	H = (S' * Y) / G;                     % m x K
end

function Y = update_Y(S, H)        
	n = size(S,1); K = size(H,2);       
	Si2 = sum(S.^2, 2);       % n x 1
	Hk2 = sum(H.^2, 1);       % 1 x K
	D = Si2 + Hk2 - 2*(S*H);  % n x K
	[~, lab] = min(D, [], 2);
	Y = zeros(n,K); idx = sub2ind([n,K], (1:n)', lab); 
	Y(idx) = 1;
end


function Z = build_anchor_graph(X, anchors, r, is_knn) %Xs:n * d; anchors:m * d
	n = size(X,1);
	m = size(anchors,1);
	if is_knn == 1
		D = pdist2(X, anchors);         % n x m
		[Dsrt, Isrt] = sort(D, 2, 'ascend');
		idx = Isrt(:,1:r);
		sigma = mean(Dsrt(:,1:r), 'all'); 
		sigma = max(sigma, 1e-6);
		Z = zeros(n, m);
		for i=1:n
			js = idx(i,:);
			w = exp(-(D(i,js).^2)/(2*sigma^2));
			Z(i,js) = w / (sum(w)+1e-12);
		end
	else % Align then Fusion: Generalized Large-scale Multi-view Clustering with Anchor Matching Correspondences
		M = anchors * X'; %Ai d * m, X:d * n

		for ii=1:n
			idx = 1:m;
			pp(idx,ii) = EProjSimplex_new(M(idx,ii));
		end
		Z = pp';
		clear pp;
	end
end

function A = norm_adj_from_Z(Z)
	A0 = Z' * Z; 
	A0(A0<0)=0;
	d  = sum(A0,2) + 1e-8;
	Dm = diag(1./sqrt(d));
	A = Dm * A0 * Dm;
end

function Q = topk_eigvecs(A, k)
	k = min(k, size(A,1));
	opts.isreal = true; 
	opts.issym = true;
	try
		[VV,~] = eigs((A+A')/2, k, 'largestreal', opts);
	catch
		[Vfull, D] = eig((A+A')/2);
		[~,idx] = sort(diag(D), 'descend');
		VV = Vfull(:, idx(1:k));
	end
	[Q,~] = qr(VV,0);
	% Q = VV;
end

function C = content_cost(Z, S)
	Zi2 = sum(Z.^2,1)'; 
	Sj2 = sum(S.^2,1);
	C = Zi2 + Sj2 - 2*(Z'*S);
	C = max(C, 0);
end

function C = rowsq_cost(Q, U)
	Qi2 = sum(Q.^2,2); 
	Uj2 = sum(U.^2,2)';
	C = Qi2 + Uj2 - 2*(Q * U');
	C = max(C,0);
end

function P = hungarian_from_cost(C)
	m = size(C,1);
	pairs = matchpairs(C, 1e10);
	P = zeros(m);
	P(sub2ind([m,m], pairs(:,1), pairs(:,2))) = 1;
end


