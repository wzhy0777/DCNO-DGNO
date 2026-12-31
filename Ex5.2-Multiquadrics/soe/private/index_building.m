function [iup,imd,ilow,inb] = index_building(x,y,delta)
%%Build index table for target x corresponding to source term y
%
% setting up iup, imed, ilow
%
%  iup(n)  =  j---> x(n) < [y(j),y(j+1)]
%  imd(n) =  j---> x(n) \in [y(j),y(j+1)]
%  ilow(n) =  j---> x(n) > [y(j-1),y(j)]
% 
% On inb(n,2): 
%
% find [y_j0, y_j1] such that [x-delta, x+ delta] are included 
%
%  j0 = inb(n,1); j1 = inb(n,2); for point x(n)
%
nx = length(x); ny = length(y);
iup= -1*ones(nx,1); imd = iup; ilow = iup; % meaningless if value if -1

epsidn =1e-15;
j =1; 
for n = 1:nx
	t2 = x(n)-y(j+1); % [y(j),y(j+1)]
      while ( t2>-epsidn && j<= ny-2)  % x(n) >= -y(j+1)
          j = j +1; t2 = x(n)-y(j+1);
      end
	if( t2 <-epsidn )
	      imd(n) = j ; 
	      if(j<=(ny-2)) iup(n) = j+1; end;
	      if(j>1) ilow(n) = j; end;
	else  
	      ilow(n) = ny;
	end
end

inb = ones( length(x),2);

j0 = 1;
j1 = 1;
for  n = 1:nx
	while ( y(j0) <=  x(n)-delta && j0<=ny-1)
		inb(n,1) = max(1,j0);
		j0 = j0 +1;
	end
	j0 = inb(n,1);

	while( y(j1) < x(n)+delta && j1 <= ny-1 )
		j1 = j1 +1;
	end
	inb(n,2) = j1;

end
end 


