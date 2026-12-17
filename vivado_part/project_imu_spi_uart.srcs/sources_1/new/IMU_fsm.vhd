library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

entity IMU_fsm is
    Port ( 
        clk         : in std_logic;
        rst         : in std_logic;
        data_in     : in std_logic_vector(7 downto 0);
        new_data    : in std_logic;
        
        data_out    : out std_logic_vector(15 downto 0);
        data_ready  : out std_logic
    );
end IMU_fsm;

architecture fsm of IMU_fsm is
   signal prev_data: std_logic_vector(7 downto 0);
   
   -- Architecture Declarations
   TYPE STATE_TYPE IS (s0, s1);

   -- State vector declaration
   ATTRIBUTE state_vector : string;
   ATTRIBUTE state_vector OF fsm : ARCHITECTURE IS "current_state" ;


   -- Declare current and next state signals
   SIGNAL current_state : STATE_TYPE ;
   SIGNAL next_state : STATE_TYPE ;

begin

   ----------------------------------------------------------------------------
   clocked : PROCESS(clk, rst)
   ----------------------------------------------------------------------------
   BEGIN
      IF (rst = '1') THEN
         current_state <= s0;
         -- Reset Values
         prev_data <= (others => '0');
      ELSIF (rising_edge(clk)) THEN
         current_state <= next_state;
         -- Default Assignment To Internals
         IF current_state = s0 AND new_data = '1' THEN
            prev_data <= data_in;
         END IF;
      END IF;

   END PROCESS clocked;

   ----------------------------------------------------------------------------
   nextstate : PROCESS (current_state, new_data)
   ----------------------------------------------------------------------------
   BEGIN
      CASE current_state IS
      WHEN s0 =>
         IF new_data = '1' THEN
            next_state <= s1;
         ELSE
            next_state <= s0;
         END IF;
         
      WHEN s1 =>
         IF new_data = '1' THEN
            next_state <= s0;
         ELSE
            next_state <= s1;
         END IF;
         
      WHEN OTHERS =>
         next_state <= s0;
      END CASE;

   END PROCESS nextstate;

   ----------------------------------------------------------------------------
   output : PROCESS (current_state)
   ----------------------------------------------------------------------------
   BEGIN
      -- Default Assignment
      data_ready <= '0';
      data_out   <= (others => '0');
      -- Default Assignment To Internals

      -- Combined Actions
      CASE current_state IS
      WHEN s0 =>
         data_ready <= '0';
      WHEN s1 =>
         data_ready <= '1';
         data_out <= data_in & prev_data;
      WHEN OTHERS =>
         NULL;
      END CASE;

   END PROCESS output;


end fsm;
