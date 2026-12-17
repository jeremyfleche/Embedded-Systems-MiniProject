library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

-- Uncomment the following library declaration if instantiating
-- any Xilinx leaf cells in this code.
--library UNISIM;
--use UNISIM.VComponents.all;

entity BRAM_IMU_controler is
    port (
        clk        : in  std_logic;
        rst        : in  std_logic;
        data_in    : in std_logic_vector(15 downto 0);
        new_data   : in std_logic;

        bram_dout  : out  std_logic_vector(31 downto 0);
        bram_addr  : out std_logic_vector(31 downto 0);
        bram_we    : out std_logic_vector(3 downto 0);
        bram_en    : out std_logic
    );
end BRAM_IMU_controler;

architecture Behavioral of BRAM_IMU_controler is

    constant MAX_ADDR : unsigned(2 downto 0) := to_unsigned(5, 3);
    signal addr_count : unsigned(2 downto 0) := (others => '0');

begin

    process(clk)
    begin
        if rising_edge(clk) then

            if rst = '1' then
                addr_count <= (others => '0');
                bram_we   <= "0000";
                bram_dout <= (others => '0');

            else

                bram_we <= "0000";

                if new_data = '1' then
                    bram_addr <= (31 downto 5 => '0') & std_logic_vector(addr_count) & "00";
                    bram_dout <= x"0000" & data_in;
                    bram_we   <= "1111";
                    if addr_count = MAX_ADDR then
                        addr_count <= (others => '0');
                    else
                        addr_count <= addr_count + 1;
                    end if;
                end if;
            end if;
        end if;
    end process;

    bram_en <= '1';

end Behavioral;
